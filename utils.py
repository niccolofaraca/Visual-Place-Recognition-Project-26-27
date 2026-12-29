"""Training helpers, reproducibility, and checkpoint persistence."""

import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # Ensure deterministic behavior in cuDNN (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def contrastive_loss(descriptors, labels, margin=0.5):
    """Uses the cosine similarity and the active negative pairs margin, returning a scalar loss."""

    f_bar = F.normalize(descriptors.float(), p=2, dim=1)

    sim_matrix = f_bar @ f_bar.T
    valid_pairs = ~torch.eye(labels.size(0), dtype=torch.bool, device=descriptors.device)

    same_place = labels.unsqueeze(1) == labels.unsqueeze(0)
    pos_mask = same_place & valid_pairs
    neg_mask = (~same_place) & valid_pairs

    pos_loss = F.relu(1.0 - sim_matrix[pos_mask])
    neg_loss = F.relu(sim_matrix[neg_mask] - margin)

    active_negatives = (sim_matrix[neg_mask] > margin).sum()
    num_active = pos_mask.sum() + active_negatives

    if num_active == 0:
        return (pos_loss.sum() + neg_loss.sum()) * 0.0

    return (pos_loss.sum() + neg_loss.sum()) / num_active

# Loss reduction ablation
def contrastive_loss_separate(descriptors, labels, margin=0.5):
    """Average positive and negative active losses separately."""

    # 1. Normalize descriptors and compute cosine similarities
    descriptors = F.normalize(descriptors.float(), p=2, dim=1)
    similarities = descriptors @ descriptors.T

    # 2. Identify positive and negative pairs
    same_place = labels[:, None] == labels[None, :]

    self_pairs = torch.eye(
        len(labels),
        dtype=torch.bool,
        device=descriptors.device
    )

    positive_pairs = same_place & ~self_pairs
    negative_pairs = ~same_place

    # 3. Compute individual pair losses
    positive_losses = F.relu(1 - similarities[positive_pairs])
    negative_losses = F.relu(similarities[negative_pairs] - margin)

    # 4. Keep only pairs with non-zero loss
    positive_losses = positive_losses[positive_losses > 0]
    negative_losses = negative_losses[negative_losses > 0]

    # 5. Average positive and negative losses separately
    mean_positive = positive_losses.sum() / max(positive_losses.numel(), 1)
    mean_negative = negative_losses.sum() / max(negative_losses.numel(), 1)

    return mean_positive + mean_negative


def contrastive_loss_all_pairs(descriptors, labels, margin=0.5):
    """Average contrastive loss over all positive and negative pairs."""

    # 1. Normalize descriptors and compute cosine similarities
    descriptors = F.normalize(descriptors.float(), p=2, dim=1)
    similarities = descriptors @ descriptors.T

    # 2. Identify positive and negative pairs
    same_place = labels[:, None] == labels[None, :]

    self_pairs = torch.eye(
        len(labels),
        dtype=torch.bool,
        device=descriptors.device
    )

    positive_pairs = same_place & ~self_pairs
    negative_pairs = ~same_place

    # 3. Compute individual pair losses
    positive_losses = F.relu(1 - similarities[positive_pairs])
    negative_losses = F.relu(similarities[negative_pairs] - margin)

    # 4. Average over all pairs
    total_pairs = positive_losses.numel() + negative_losses.numel()

    return (
        positive_losses.sum() + negative_losses.sum()
    ) / max(total_pairs, 1)



def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "truncate": args.truncate,
        "similarity_margin": args.similarity_margin,
        "loss_reduction": args.loss_reduction,
        "training_split_hash": getattr(args, "training_split_hash", None),
        "training_config": {
            "batch_size": args.batch_size,
            "images_per_place": args.images_per_place,
            "min_images_per_place": args.min_images_per_place,
            "val_fraction": args.val_fraction,
            "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
