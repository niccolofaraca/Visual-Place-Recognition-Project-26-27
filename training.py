"""GSV-XS training loop and resumable checkpoint handling."""

import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import make_transform
from evaluation import validation_recall
from models import ResNetDescriptor
from utils import contrastive_loss, contrastive_loss_separate, contrastive_loss_all_pairs, save_checkpoint
from sklearn.cluster import MiniBatchKMeans
import torch.nn.functional as F



def _restore_rng_state(checkpoint):
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )


def _write_history(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)

def _synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def train(args, device):
    places = group_gsv_images(args.train_dir, min_images_per_place=1)
    split = json.loads(args.split_file.read_text())

    training_ids = sorted(split["train"])
    validation_ids = sorted(split["validation"])

    train_set = set(training_ids)
    val_set = set(validation_ids)

    if not train_set or not val_set:
        raise ValueError("Training or validation split is empty.")

    if len(train_set) != len(training_ids) or len(val_set) != len(validation_ids):
        raise ValueError("Duplicate place IDs in the split.")

    if train_set & val_set:
        raise ValueError("Training and validation share place IDs.")

    if train_set | val_set != set(places):
        raise ValueError("The saved split does not match the dataset.")


    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )

    args.training_split_hash = hashlib.sha256(
        split_payload.encode()
    ).hexdigest()

    if args.training_split_hash != split["split_hash"]:
        raise ValueError("Split hash does not match.")

    args.val_fraction = split["validation_fraction"]

    minimum_images = max(
        args.images_per_place,
        args.min_images_per_place,
    )

    training_ids = [
        pid for pid in training_ids
        if len(places[pid]) >= minimum_images
    ]

    if any(len(places[pid]) < 2 for pid in validation_ids):
        raise ValueError("Validation places must contain at least two images.")

    if len(training_ids) < args.batch_size:
        raise ValueError("Not enough training places for the requested batch size.")

    print(
        f"GSV-XS split: {len(training_ids)} eligible train places, "
        f"{len(validation_ids)} validation places"
    )
    print(f"Split SHA-256: {args.training_split_hash}")

    training_dataset = PlaceDataset(
        {place_id: places[place_id] for place_id in training_ids},
        make_transform(training=True),
        args.images_per_place,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )

    if len(training_loader) == 0:
        raise ValueError("The training DataLoader contains no batches")

    model = ResNetDescriptor(
        aggregation=args.aggregation,
        pretrained=args.resume is None,
        backbone_training=args.backbone_training,
        backbone_name=args.backbone,
        truncate=args.truncate,
    ).to(device)

    if args.aggregation == "netvlad" and args.resume is None:
        print("Initializing NetVLAD centroids with MiniBatchKMeans...")
        initialize_netvlad_from_kmeans(
            model,
            training_loader,
            device,
            max_descriptors=100_000,
            seed=args.seed,
        )
        print("NetVLAD centroids initialized.")

    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("backbone_training") != args.backbone_training:
            raise ValueError("Resume checkpoint backbone mode does not match --backbone-training.")
        if checkpoint.get("backbone") != args.backbone:
            raise ValueError("Resume checkpoint architecture does not match --backbone.")
        if checkpoint.get("aggregation") != args.aggregation:
            raise ValueError("Resume checkpoint aggregation does not match --aggregation.")
        if checkpoint.get("truncate") != args.truncate:
            raise ValueError("Resume checkpoint truncate does not match --truncate.")
        if checkpoint.get("similarity_margin") != args.similarity_margin:
            raise ValueError("Resume checkpoint similarity margin does not match --similarity-margin.")
        if checkpoint.get("loss_reduction", "joint") != args.loss_reduction:
            raise ValueError("Resume checkpoint loss reduction doesn't match --loss-reduction.")
        saved_config = checkpoint.get("training_config")
        if saved_config is not None:
            current_config = {
                "batch_size": args.batch_size,
                "images_per_place": args.images_per_place,
                "min_images_per_place": args.min_images_per_place,
                "val_fraction": args.val_fraction,
                "steps_per_epoch": args.steps_per_epoch,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
            }
            mismatched = [
                key
                for key, value in saved_config.items()
                if current_config.get(key) != value
            ]
            if mismatched:
                raise ValueError(
                    "Resume checkpoint training settings do not match: "
                    + ", ".join(mismatched)
                )
        saved_split_hash = checkpoint.get("training_split_hash")
        if saved_split_hash and saved_split_hash != args.training_split_hash:
            raise ValueError(
                "Resume checkpoint was created with a different GSV-XS place split."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_recall = checkpoint["best_validation_recall_at_1"]
        _restore_rng_state(checkpoint)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "training_history.json"
    previous_history = (
        json.loads(history_path.read_text())
        if args.resume and history_path.is_file()
        else {}
    )
    history = previous_history.get("history", [])

    if args.resume:
        for epoch_result in history:
            if epoch_result["processed_batches"] != args.steps_per_epoch:
                raise ValueError("Previous epochs use a different number of training steps.")

    best_epoch = previous_history.get("best_epoch", start_epoch - 1)
    wandb_run = None
    if args.wandb_project:
        import wandb
        run_id_path = args.output_dir / "wandb_run_id.txt"
        run_id = (
            run_id_path.read_text().strip()
            if args.resume and run_id_path.is_file()
            else None
        )
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.output_dir.name,
            id=run_id,
            resume="allow" if run_id else None,
            config=json.loads(json.dumps(vars(args), default=str)),
        )

        run_id_path.write_text(wandb_run.id)

    loss_functions = {
        "joint": contrastive_loss,
        "separate": contrastive_loss_separate,
        "all_pairs": contrastive_loss_all_pairs,
    }

    loss_function = loss_functions[args.loss_reduction]
    print(f"Loss reduction: {args.loss_reduction}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        loss_total, steps = 0.0, 0
        processed_images = 0
        _synchronize_device(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        training_start = time.perf_counter()
        training_iterator = iter(training_loader)

        for _ in range(args.steps_per_epoch):
            try:
                images, labels = next(training_iterator)
            except StopIteration:
                training_iterator = iter(training_loader)
                images, labels = next(training_iterator)

            images = images.flatten(0, 1).to(device, non_blocking=True)
            labels = labels.flatten().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float32,
                enabled=device.type == "cuda",
            ):
                descriptors = model(images)
            loss = loss_function(descriptors, labels, args.similarity_margin)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item()
            steps += 1
            processed_images += images.size(0)

        del training_iterator
        assert steps == args.steps_per_epoch
        assert processed_images == (args.steps_per_epoch * args.batch_size * args.images_per_place)
        _synchronize_device(device)
        training_time = time.perf_counter() - training_start
        training_throughput = processed_images / training_time
        peak_allocated_memory_mb = None
        peak_reserved_memory_mb = None

        if device.type == "cuda":
            peak_allocated_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_reserved_memory_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        validation_start = time.perf_counter()
        val_recalls = validation_recall(model, places, validation_ids, device, args)
        _synchronize_device(device)
        validation_time = time.perf_counter() - validation_start
        current_recall = val_recalls[0]
        improved = current_recall >= best_recall
        if improved:
            best_recall = current_recall
            best_epoch = epoch
        mean_loss = loss_total / steps
        history.append(
            {
                "epoch": epoch,
                "mean_train_loss": mean_loss,
                "processed_batches": steps,
                "processed_images": processed_images,
                "training_time_seconds": training_time,
                "validation_time_seconds": validation_time,
                "training_throughput_images_per_second": training_throughput,
                "peak_allocated_gpu_memory_mib": peak_allocated_memory_mb,
                "peak_reserved_gpu_memory_mib": peak_reserved_memory_mb,
                "validation_R@1": val_recalls[0],
                "validation_R@5": val_recalls[1],
                "validation_R@10": val_recalls[2],
                "validation_R@20": val_recalls[3],
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
            f"validation R@1/R@5/R@10/R@20={val_recalls}"
        )
        print(
            f"Training time: {training_time:.2f} s | "
            f"Validation time: {validation_time:.2f} s | "
            f"Throughput: {training_throughput:.2f} images/s"
        )

        print(
            f"Processed batches: {steps} | "
            f"Processed images: {processed_images}"
        )

        if device.type == "cuda":
            print(
                f"Peak allocated GPU memory: "
                f"{peak_allocated_memory_mb:.2f} MiB | "
                f"Peak reserved GPU memory: "
                f"{peak_reserved_memory_mb:.2f} MiB"
            )
        save_checkpoint(
            args.output_dir / "last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            best_recall,
            args,
        )
        if improved:
            save_checkpoint(
                args.output_dir / "best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                best_recall,
                args,
            )
        _write_history(
            history_path,
            {
                "backbone_training": args.backbone_training,
                "backbone": args.backbone,
                "aggregation": args.aggregation,
                "truncate": args.truncate,
                "similarity_margin": args.similarity_margin,
                "loss_reduction": args.loss_reduction,
                "training_args": {
                    "epochs": args.epochs,
                    "steps_per_epoch": args.steps_per_epoch,
                    "batch_size_places": args.batch_size,
                    "images_per_place": args.images_per_place,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                },
                "history": history,
                "best_epoch": best_epoch,
                "best_validation_R@1": best_recall,
            },
        )

        if wandb_run is not None:
            wandb_run.log(history[-1], step=epoch)
            wandb_run.summary["best_validation_R@1"] = best_recall
            wandb_run.summary["best_epoch"] = best_epoch

    if wandb_run is not None:
        wandb_run.finish()

@torch.no_grad()
def initialize_netvlad_from_kmeans(model, loader, device, max_descriptors=100_000, seed=42):
    model.eval()
    collected = []
    total = 0

    for images, _ in loader:
        images = images.flatten(0, 1).to(device, non_blocking=True)
        feats = model.extract_features(images)          # [B, C, H, W]
        b, c, h, w = feats.shape
        local_desc = feats.permute(0, 2, 3, 1).reshape(-1, c)  # [B*H*W, C]
        local_desc = F.normalize(local_desc.float(), p=2, dim=1)

        collected.append(local_desc.cpu().numpy())
        total += local_desc.size(0)
        if total >= max_descriptors:
            break

    X = np.concatenate(collected, axis=0)[:max_descriptors]
    kmeans = MiniBatchKMeans(
        n_clusters=model.netvlad.num_clusters,
        random_state=seed,
        batch_size=4096,
        n_init="auto",
    )
    kmeans.fit(X)

    centers = torch.from_numpy(kmeans.cluster_centers_)
    model.netvlad.init_centroids(centers)