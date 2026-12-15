"""Unit and integration tests for EarlyStopping and resumable training."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from early_stopping import EarlyStopping
import training as train_module


# ---------------------------------------------------------------------------
# 1. Unit test sulla logica pura di EarlyStopping
# ---------------------------------------------------------------------------

class TestEarlyStoppingLogic(unittest.TestCase):

    def test_initial_state(self):
        es = EarlyStopping(patience=3, min_epochs=5, min_delta=0.1)
        self.assertIsNone(es.reference_recall)
        self.assertEqual(es.counter, 0)
        self.assertFalse(es.should_stop)

    def test_continues_while_improving(self):
        es = EarlyStopping(patience=3, min_epochs=1, min_delta=0.1)
        for epoch, recall in enumerate([10.0, 15.0, 20.5, 30.0], start=1):
            self.assertFalse(es.step(recall, epoch))
            self.assertEqual(es.counter, 0)
            self.assertAlmostEqual(es.reference_recall, recall)
            self.assertFalse(es.should_stop)

    def test_stops_after_patience_stalled_epochs(self):
        es = EarlyStopping(patience=3, min_epochs=1, min_delta=0.0)
        self.assertFalse(es.step(50.0, epoch=1))
        self.assertEqual(es.counter, 0)

        self.assertFalse(es.step(50.0, epoch=2))
        self.assertEqual(es.counter, 1)

        self.assertFalse(es.step(49.5, epoch=3))
        self.assertEqual(es.counter, 2)

        self.assertTrue(es.step(49.0, epoch=4))
        self.assertEqual(es.counter, 3)
        self.assertTrue(es.should_stop)
        self.assertAlmostEqual(es.reference_recall, 50.0)

    def test_equal_recall_with_zero_min_delta_increments_counter(self):
        es = EarlyStopping(patience=2, min_epochs=1, min_delta=0.0)
        self.assertFalse(es.step(60.0, epoch=1))
        self.assertFalse(es.step(60.0, epoch=2))
        self.assertEqual(es.counter, 1)
        self.assertTrue(es.step(60.0, epoch=3))
        self.assertEqual(es.counter, 2)

    def test_min_delta_threshold_and_reset(self):
        es = EarlyStopping(patience=3, min_epochs=1, min_delta=0.5)
        self.assertFalse(es.step(50.0, epoch=1))

        # Sotto min_delta: non aggiorna reference_recall e incrementa counter
        self.assertFalse(es.step(50.25, epoch=2))
        self.assertFalse(es.step(50.49, epoch=3))
        self.assertEqual(es.counter, 2)
        self.assertAlmostEqual(es.reference_recall, 50.0)

        # Esattamente +min_delta (50.0 + 0.5 == 50.5): miglioramento valido -> reset
        self.assertFalse(es.step(50.5, epoch=4))
        self.assertEqual(es.counter, 0)
        self.assertAlmostEqual(es.reference_recall, 50.5)

        # Ora servono altre 3 epoche senza miglioramento >= 0.5
        self.assertFalse(es.step(50.9, epoch=5))
        self.assertFalse(es.step(50.9, epoch=6))
        self.assertTrue(es.step(50.9, epoch=7))

    def test_min_epochs_delays_stop_while_counting(self):
        es = EarlyStopping(patience=2, min_epochs=5, min_delta=0.0)
        self.assertFalse(es.step(50.0, epoch=1))
        self.assertFalse(es.step(49.0, epoch=2))  # counter = 1
        self.assertFalse(es.step(48.0, epoch=3))  # counter = 2 (>= patience), ma epoch < 5
        self.assertEqual(es.counter, 2)
        self.assertFalse(es.should_stop)

        self.assertFalse(es.step(47.0, epoch=4))  # counter = 3, ma epoch < 5
        self.assertEqual(es.counter, 3)
        self.assertFalse(es.should_stop)

        self.assertTrue(es.step(46.0, epoch=5))   # epoch == min_epochs e counter >= patience -> STOP
        self.assertEqual(es.counter, 4)
        self.assertTrue(es.should_stop)

    def test_improvement_at_min_epochs_prevents_stop(self):
        es = EarlyStopping(patience=2, min_epochs=5, min_delta=0.1)
        self.assertFalse(es.step(50.0, epoch=1))
        self.assertFalse(es.step(49.0, epoch=2))  # counter = 1
        self.assertFalse(es.step(48.0, epoch=3))  # counter = 2
        self.assertFalse(es.step(47.0, epoch=4))  # counter = 3

        # Un miglioramento valido proprio a min_epochs azzera counter e impedisce lo stop
        self.assertFalse(es.step(51.0, epoch=5))
        self.assertEqual(es.counter, 0)
        self.assertAlmostEqual(es.reference_recall, 51.0)
        self.assertFalse(es.should_stop)

    def test_should_stop_is_sticky(self):
        es = EarlyStopping(patience=1, min_epochs=1, min_delta=0.0)
        self.assertFalse(es.step(50.0, epoch=1))
        self.assertTrue(es.step(49.0, epoch=2))

        # Una volta fermato, ulteriori chiamate restano True senza alterare lo stato
        self.assertTrue(es.step(99.0, epoch=3))
        self.assertEqual(es.counter, 1)
        self.assertAlmostEqual(es.reference_recall, 50.0)

    def test_non_finite_recall_raises(self):
        es = EarlyStopping(patience=2, min_epochs=1, min_delta=0.1)
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_value=bad_value):
                with self.assertRaises(ValueError):
                    es.step(bad_value, epoch=1)

    def test_state_dict_roundtrip(self):
        es = EarlyStopping(patience=3, min_epochs=2, min_delta=0.25)
        self.assertFalse(es.step(60.0, epoch=1))
        self.assertFalse(es.step(59.0, epoch=2))
        self.assertFalse(es.step(59.0, epoch=3))
        self.assertEqual(es.counter, 2)

        saved = es.state_dict()

        restored = EarlyStopping(patience=3, min_epochs=2, min_delta=0.25)
        restored.load_state_dict(saved)

        self.assertEqual(restored.counter, 2)
        self.assertAlmostEqual(restored.reference_recall, 60.0)
        self.assertFalse(restored.should_stop)

        # Manca 1 sola epoca senza miglioramenti
        self.assertTrue(restored.step(58.0, epoch=4))
        self.assertTrue(restored.should_stop)

    def test_load_state_dict_rejects_config_mismatch(self):
        es = EarlyStopping(patience=3, min_epochs=5, min_delta=0.1)
        saved = es.state_dict()

        for kwargs in (
            {"patience": 4, "min_epochs": 5, "min_delta": 0.1},
            {"patience": 3, "min_epochs": 6, "min_delta": 0.1},
            {"patience": 3, "min_epochs": 5, "min_delta": 0.2},
        ):
            with self.subTest(kwargs=kwargs):
                other = EarlyStopping(**kwargs)
                with self.assertRaises(ValueError):
                    other.load_state_dict(saved)


# ---------------------------------------------------------------------------
# 2. Test di integrazione con train(), save_checkpoint() e --resume (CPU)
# ---------------------------------------------------------------------------

class DummyPlaceDataset(Dataset):
    def __init__(self, places, transform, images_per_place):
        self.place_ids = sorted(places)
        self.images_per_place = images_per_place

    def __len__(self):
        return len(self.place_ids)

    def __getitem__(self, idx):
        images = torch.randn(self.images_per_place, 3, 8, 8)
        labels = torch.full((self.images_per_place,), idx, dtype=torch.long)
        return images, labels


class DummyModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.net = nn.Linear(3 * 8 * 8, 8)

    def forward(self, x):
        return self.net(x.flatten(1))


def make_args(output_dir, **overrides):
    base = dict(
        train_dir=output_dir / "fake_gsv",
        output_dir=output_dir,
        resume=None,
        epochs=10,
        steps_per_epoch=1,
        batch_size=2,
        images_per_place=2,
        min_images_per_place=2,
        val_fraction=0.2,
        num_workers=0,
        learning_rate=1e-2,
        weight_decay=1e-4,
        seed=42,
        backbone="resnet18",
        backbone_training="full",
        aggregation="gem",
        truncate=None,
        similarity_margin=0.5,
        early_stopping=True,
        patience=2,
        min_epochs=1,
        min_delta=0.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def patched_training_env(recall_sequence):
    recalls = iter(recall_sequence)
    fake_places = {
        f"place_{i}": [f"img_{i}_{j}.jpg" for j in range(3)]
        for i in range(6)
    }
    stack = ExitStack()
    stack.enter_context(
        patch.object(train_module, "group_gsv_images", return_value=fake_places)
    )
    stack.enter_context(
        patch.object(train_module, "PlaceDataset", DummyPlaceDataset)
    )
    stack.enter_context(
        patch.object(train_module, "make_transform", return_value=None)
    )
    stack.enter_context(
        patch.object(train_module, "ResNetDescriptor", DummyModel)
    )
    stack.enter_context(
        patch.object(
            train_module,
            "validation_recall",
            side_effect=lambda *a, **kw: (next(recalls), 0.0, 0.0, 0.0),
        )
    )
    return stack


class TestEarlyStoppingTrainingIntegration(unittest.TestCase):

    def test_train_stops_early_and_saves_checkpoints_and_history(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            # Epoca 1: 40 (ref), Epoca 2: 50 (ref), Epoca 3: 49 (c=1), Epoca 4: 48 (c=2 -> STOP)
            args = make_args(out_dir, epochs=10, patience=2, min_epochs=1, min_delta=0.0)

            with patched_training_env([40.0, 50.0, 49.0, 48.0, 99.0]):
                train_module.train(args, torch.device("cpu"))

            history = json.loads((out_dir / "training_history.json").read_text())
            self.assertEqual(history["completed_epochs"], 4)
            self.assertEqual(history["stop_reason"], "early_stopping")
            self.assertEqual(history["best_epoch"], 2)
            self.assertAlmostEqual(history["best_validation_R@1"], 50.0)
            self.assertTrue(history["early_stopping"]["triggered"])
            self.assertTrue((out_dir / "last.pt").is_file())
            self.assertTrue((out_dir / "best.pt").is_file())

            last_ckpt = torch.load(out_dir / "last.pt", weights_only=False)
            self.assertTrue(last_ckpt["early_stopping_state"]["should_stop"])
            self.assertEqual(last_ckpt["early_stopping_state"]["counter"], 2)

    def test_train_resume_restores_state_and_exits_if_already_stopped(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            # Run 1 (epoche 1..3): 50 (ref), 49 (c=1), 48 (c=2) con patience=3 -> finisce per max_epochs
            args1 = make_args(out_dir, epochs=3, patience=3, min_epochs=1, min_delta=0.0)
            with patched_training_env([50.0, 49.0, 48.0]):
                train_module.train(args1, torch.device("cpu"))

            h1 = json.loads((out_dir / "training_history.json").read_text())
            self.assertEqual(h1["completed_epochs"], 3)
            self.assertEqual(h1["stop_reason"], "max_epochs")

            # Run 2 (resume da last.pt): manca 1 sola epoca stagnante -> si ferma a epoca 4
            args2 = make_args(
                out_dir,
                resume=out_dir / "last.pt",
                epochs=10,
                patience=3,
                min_epochs=1,
                min_delta=0.0,
            )
            with patched_training_env([47.0, 99.0]):
                train_module.train(args2, torch.device("cpu"))

            h2 = json.loads((out_dir / "training_history.json").read_text())
            self.assertEqual(h2["completed_epochs"], 4)
            self.assertEqual(h2["stop_reason"], "early_stopping")

            # Run 3 (resume da checkpoint già fermato): deve uscire subito senza fare epoca 5
            args3 = make_args(
                out_dir,
                resume=out_dir / "last.pt",
                epochs=10,
                patience=3,
                min_epochs=1,
                min_delta=0.0,
            )
            with patched_training_env([100.0]):
                train_module.train(args3, torch.device("cpu"))

            h3 = json.loads((out_dir / "training_history.json").read_text())
            self.assertEqual(h3["completed_epochs"], 4)

    def test_train_resume_rejects_mismatched_mode_and_hyperparams(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            args1 = make_args(out_dir, epochs=1, early_stopping=True, patience=3)
            with patched_training_env([50.0]):
                train_module.train(args1, torch.device("cpu"))

            # Disabilitare early stopping durante il resume -> ValueError
            args_mode_mismatch = make_args(
                out_dir,
                resume=out_dir / "last.pt",
                epochs=2,
                early_stopping=False,
            )
            with patched_training_env([55.0]):
                with self.assertRaisesRegex(ValueError, "early stopping mode"):
                    train_module.train(args_mode_mismatch, torch.device("cpu"))

            # Cambiare patience durante il resume -> ValueError da load_state_dict
            args_param_mismatch = make_args(
                out_dir,
                resume=out_dir / "last.pt",
                epochs=2,
                early_stopping=True,
                patience=5,
            )
            with patched_training_env([55.0]):
                with self.assertRaisesRegex(ValueError, "configuration mismatch: patience"):
                    train_module.train(args_param_mismatch, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main(verbosity=2)