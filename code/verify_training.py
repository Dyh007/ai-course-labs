"""Check MLE loss accounting, learning-rate scheduling, and checkpoint resume."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import runner
from data import BOS, EOS, PAD, SPECIAL_TOKENS
from model import MI2LaTeX


class TinyFormulas:
    records = [{"id": "one", "bucket": (16, 16)}, {"id": "two", "bucket": (16, 16)}]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image = torch.zeros(1, 16, 16)
        image[:, 6 + index:9 + index, 4:12] = 1
        return image, ([4], [5, 4])[index], self.records[index]


class TrainingChecks(unittest.TestCase):
    def assert_checkpoint_state_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, Mapping):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_checkpoint_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for item, reference in zip(actual, expected, strict=True):
                self.assert_checkpoint_state_equal(item, reference)
        else:
            self.assertEqual(actual, expected)

    def test_teacher_forcing_counts_eos_but_ignores_pad(self):
        class ScriptedModel(MI2LaTeX):
            def __init__(self):
                super().__init__(6, embedding_dim=4, hidden_size=4, layers=1, channels=(4,) * 6)

            def forward(self, images, inputs):
                torch.testing.assert_close(inputs, torch.tensor([[BOS, 4, EOS], [BOS, 5, 4]]))
                targets = torch.tensor([[4, EOS, 5], [5, 4, EOS]])
                probabilities = torch.full((2, 3, 6), 0.05)
                probabilities.scatter_(-1, targets.unsqueeze(-1), 0.75)
                return probabilities.log()

        labels = torch.tensor([[BOS, 4, EOS, PAD], [BOS, 5, 4, EOS]])
        loader = [(torch.empty(2, 1, 16, 16), labels, [])]
        model = ScriptedModel()
        for masked, probability in ((False, 0.75), (True, 0.75 / 0.90)):
            with self.subTest(mask_special=masked), torch.inference_mode():
                result = runner.mle_pass(model, loader, torch.device("cpu"), 1.0, mask_special=masked)
                self.assertEqual(result["tokens"], 5)
                self.assertEqual(result["token_accuracy"], 1.0)
                self.assertEqual(result["eos_token_accuracy"], 1.0)
                self.assertAlmostEqual(result["loss"], -torch.tensor(probability).log().item(), places=6)

    def test_scheduler_resume_matches_uninterrupted_training(self):
        vocab = [*SPECIAL_TOKENS, "x", "y"]
        train = TinyFormulas()
        datasets = {"train": train, "val": TinyFormulas()}
        device = torch.device("cpu")
        run = {"id": "training-regression", "decode_max_steps": 4}
        config = {
            "seed": 42, "device": "cpu", "batch_size": 2, "protocol_version": 3,
            "mle_epochs": 5, "mle_lr": 0.02, "gradient_clip": 0.000001,
            "mle_lr_scheduler": {"factor": 0.5, "patience": 1, "min_lr": 0.006},
            "model": {"channels": [4] * 6, "embedding_dim": 4, "hidden_size": 4,
                      "layers": 1, "dropout": 0.1, "bidirectional": True},
        }
        real_pass = runner.mle_pass

        def fit(output, start_epoch, interrupt_at=None):
            runner.seed_everything(config["seed"])
            model = runner.build_model(vocab, config, device)
            epoch = start_epoch

            def with_scripted_validation(model, loader, device, clip, optimizer=None, **kwargs):
                nonlocal epoch
                result = real_pass(model, loader, device, clip, optimizer, **kwargs)
                if optimizer is None:
                    if epoch == interrupt_at:
                        raise InterruptedError("simulated interruption before checkpoint")
                    # Improving accuracy and worsening loss distinguish the scheduler's monitor.
                    result.update(loss=1 + epoch / 10, token_accuracy=epoch / 10)
                    epoch += 1
                return result

            with patch.object(runner, "mle_pass", side_effect=with_scripted_validation):
                runner.train_stage("mle", model, datasets, device, vocab, config, run, output)
            return torch.load(output / "mle_latest.pt", map_location=device, weights_only=True)

        with TemporaryDirectory() as directory:
            uninterrupted = Path(directory) / "uninterrupted"
            resumed = Path(directory) / "resumed"
            uninterrupted.mkdir()
            resumed.mkdir()
            full = fit(uninterrupted, 1)
            with self.assertRaises(InterruptedError):
                fit(resumed, 1, interrupt_at=3)
            saved = torch.load(resumed / "mle_latest.pt", map_location=device, weights_only=True)
            self.assertEqual(saved["epoch"], 2)
            self.assertEqual(saved["scheduler"]["num_bad_epochs"], 1)
            continuation = fit(resumed, 3)

        expected_used = [0.02, 0.02, 0.02, 0.01, 0.01]
        expected_next = [0.02, 0.02, 0.01, 0.01, 0.006]
        for checkpoint in (full, continuation):
            history = checkpoint["history"]
            self.assertEqual([row["train"]["learning_rate"] for row in history], expected_used)
            self.assertEqual([row["train"]["next_learning_rate"] for row in history], expected_next)
            self.assertTrue(all(row["train"]["gradient_clip_fraction"] == 1.0 for row in history))
            self.assertTrue(all(row["selected"] for row in history))
            self.assertEqual(checkpoint["optimizer"]["param_groups"][0]["lr"], 0.006)
        for key in ("model", "optimizer", "scheduler"):
            self.assert_checkpoint_state_equal(continuation[key], full[key])

    def test_run_lock_rejects_another_writer_and_reopens(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with runner.exclusive_run(output):
                with self.assertRaisesRegex(RuntimeError, "Another process is writing"):
                    with runner.exclusive_run(output):
                        self.fail("second writer acquired the run lock")
            with runner.exclusive_run(output):
                self.assertTrue(output.is_dir())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(buffer=True)
