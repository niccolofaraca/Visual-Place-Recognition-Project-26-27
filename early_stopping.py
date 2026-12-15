"""Configurable and resumable early stopping."""

import math


class EarlyStopping:
    """Monitor validation Recall@1 and stop training when improvement stalls."""

    def __init__(self, patience=3, min_epochs=5, min_delta=0.1):
        self.patience = patience
        self.min_epochs = min_epochs
        self.min_delta = min_delta

        self.reference_recall = None
        self.counter = 0
        self.should_stop = False

    def step(self, current_recall, epoch):
        """Update the stopping state after validation."""

        current_recall = float(current_recall)

        if not math.isfinite(current_recall):
            raise ValueError("Validation Recall must be finite.")

        if self.should_stop:
            return True

        if (
            self.reference_recall is None
            or (
                current_recall > self.reference_recall
                and current_recall >= self.reference_recall + self.min_delta
            )
        ):
            self.reference_recall = current_recall
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = (
            epoch >= self.min_epochs
            and self.counter >= self.patience
        )

        return self.should_stop

    def state_dict(self):
        """Return the state required to resume early stopping."""

        return {
            "patience": self.patience,
            "min_epochs": self.min_epochs,
            "min_delta": self.min_delta,
            "reference_recall": self.reference_recall,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state):
        """Restore the stopping state from a checkpoint."""

        for key in ("patience", "min_epochs", "min_delta"):
            if getattr(self, key) != state[key]:
                raise ValueError(
                    f"Early stopping configuration mismatch: {key}"
                )

        self.reference_recall = state["reference_recall"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]