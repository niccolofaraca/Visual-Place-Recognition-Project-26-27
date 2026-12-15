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
from utils import contrastive_loss, save_checkpoint
from early_stopping import EarlyStopping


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

    # Dataset preparation and validation split

    places = group_gsv_images(
        args.train_dir,
        args.min_images_per_place,
    )

    all_ids = sorted(places)

    if len(all_ids) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")

    rng = np.random.default_rng(args.seed)
    shuffled_ids = rng.permutation(all_ids)

    val_count = max(1, round(len(all_ids) * args.val_fraction))

    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")

    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())

    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )

    args.training_split_hash = hashlib.sha256(
        split_payload.encode()
    ).hexdigest()

    too_small_train = [
        place_id
        for place_id in training_ids
        if len(places[place_id]) < args.images_per_place
    ]

    too_small_validation = [
        place_id
        for place_id in validation_ids
        if len(places[place_id]) < 2
    ]

    if too_small_train or too_small_validation:
        raise ValueError(
            "Not enough images per place for the requested training/validation "
            "sampling; lower the minimum-image threshold or adjust "
            "--images-per-place."
        )

    if len(training_ids) < args.batch_size:
        raise ValueError(
            f"Only {len(training_ids)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )

    print(
        f"GSV-XS split: {len(training_ids)} train places, "
        f"{len(validation_ids)} validation places; split seed={args.seed}"
    )

    # Training dataset and DataLoader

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

    # Model, optimizer and mixed-precision scaler

    model = ResNetDescriptor(
        aggregation=args.aggregation,
        pretrained=args.resume is None,
        backbone_training=args.backbone_training,
        backbone_name=args.backbone,
        truncate=args.truncate,
    ).to(device)

    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    start_epoch, best_recall = 1, -1.0

    # Optional early stopping

    early_stopper = None

    if args.early_stopping:
        early_stopper = EarlyStopping(
            patience=args.patience,
            min_epochs=args.min_epochs,
            min_delta=args.min_delta,
        )

    # Restore checkpoint when resuming training

    checkpoint = None

    if args.resume:

        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )

        if checkpoint.get("backbone_training") != args.backbone_training:
            raise ValueError(
                "Resume checkpoint backbone mode does not match --backbone-training."
            )

        if checkpoint.get("backbone") != args.backbone:
            raise ValueError(
                "Resume checkpoint architecture does not match --backbone."
            )

        if checkpoint.get("aggregation") != args.aggregation:
            raise ValueError(
                "Resume checkpoint aggregation does not match --aggregation."
            )

        if checkpoint.get("truncate") != args.truncate:
            raise ValueError(
                "Resume checkpoint truncate does not match --truncate."
            )

        if checkpoint.get("similarity_margin") != args.similarity_margin:
            raise ValueError(
                "Resume checkpoint similarity margin does not match --similarity-margin."
            )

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

        # Restore early stopping state

        saved_stopping_state = checkpoint.get("early_stopping_state")

        if (saved_stopping_state is not None) != (early_stopper is not None):
            raise ValueError(
                "Resume checkpoint early stopping mode does not match "
                "the current configuration."
            )

        if early_stopper is not None:

            early_stopper.load_state_dict(saved_stopping_state)

            if early_stopper.should_stop:
                print(
                    "Early stopping was already triggered in this checkpoint."
                )
                return

        _restore_rng_state(checkpoint)

        print(f"Resuming at epoch {start_epoch} from {args.resume}")

    # Restore previous training history

    args.output_dir.mkdir(parents=True, exist_ok=True)

    history_path = args.output_dir / "training_history.json"

    previous_history = (
        json.loads(history_path.read_text())
        if args.resume and history_path.is_file()
        else {}
    )

    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)

    # Training loop

    for epoch in range(start_epoch, args.epochs + 1):

        model.train()

        # Keep Batch Normalization running statistics frozen

        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()

        loss_total, steps = 0.0, 0
        processed_images = 0

        # Initialize computational monitoring

        _synchronize_device(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        training_start = time.perf_counter()

        # Training iterations

        for images, labels in training_loader:

            images = images.flatten(0, 1).to(
                device,
                non_blocking=True,
            )

            labels = labels.flatten().to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                descriptors = model(images)

            loss = contrastive_loss(
                descriptors,
                labels,
                args.similarity_margin,
            )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_total += loss.item()
            steps += 1
            processed_images += images.size(0)

            if steps >= args.steps_per_epoch:
                break

        if steps == 0:
            raise RuntimeError(
                "The training data loader produced no batches."
            )

        # Training performance measurements

        _synchronize_device(device)

        training_time = time.perf_counter() - training_start
        training_throughput = processed_images / training_time

        peak_allocated_memory_mb = None
        peak_reserved_memory_mb = None

        if device.type == "cuda":

            peak_allocated_memory_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            )

            peak_reserved_memory_mb = (
                torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            )

        # Validation

        validation_start = time.perf_counter()

        val_recalls = validation_recall(
            model,
            places,
            validation_ids,
            device,
            args,
        )

        _synchronize_device(device)

        validation_time = time.perf_counter() - validation_start

        # Best checkpoint selection

        current_recall = val_recalls[0]

        improved = current_recall >= best_recall

        if improved:
            best_recall = current_recall
            best_epoch = epoch

        # Early stopping evaluation

        should_stop = False
        early_stopping_state = None

        if early_stopper is not None:

            should_stop = early_stopper.step(
                current_recall,
                epoch,
            )

            early_stopping_state = early_stopper.state_dict()

            print(
                f"Early stopping: "
                f"patience counter={early_stopper.counter}/{args.patience} | "
                f"reference R@1={early_stopper.reference_recall:.2f}"
            )

        # Record epoch metrics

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
                "early_stopping_counter": (
                    early_stopper.counter
                    if early_stopper is not None
                    else None
                ),
                "early_stopping_reference_recall": (
                    early_stopper.reference_recall
                    if early_stopper is not None
                    else None
                ),
                "early_stopping_triggered": should_stop,
            }
        )

        # Display epoch results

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

        # Save latest checkpoint

        save_checkpoint(
            args.output_dir / "last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            best_recall,
            args,
            early_stopping_state=early_stopping_state,
        )

        # Save best validation checkpoint

        if improved:

            save_checkpoint(
                args.output_dir / "best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                best_recall,
                args,
                early_stopping_state=early_stopping_state,
            )

        # Determine stopping reason

        stop_reason = (
            "early_stopping"
            if should_stop
            else "max_epochs"
            if epoch == args.epochs
            else None
        )

        # Save training history

        _write_history(
            history_path,
            {
                "backbone_training": args.backbone_training,
                "backbone": args.backbone,
                "aggregation": args.aggregation,
                "truncate": args.truncate,
                "similarity_margin": args.similarity_margin,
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
                "early_stopping": {
                    "enabled": args.early_stopping,
                    "state": early_stopping_state,
                    "triggered": should_stop,
                },
                "completed_epochs": epoch,
                "stop_reason": stop_reason,
            },
        )

        # Stop only after saving all results

        if should_stop:

            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best validation R@1={best_recall:.2f}% "
                f"at epoch {best_epoch}."
            )

            break