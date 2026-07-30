from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))

try:
    import torch
except ImportError:  # The standard-library test lane intentionally has no torch.
    torch = None


@unittest.skipIf(torch is None, "PyTorch architecture tests require the GPU runtime dependencies")
class ModelArchitectureTests(unittest.TestCase):
    def test_categorical_pair_head_is_speaker_permutation_equivariant(self) -> None:
        from model.architecture import CategoricalSubsetHead

        torch.manual_seed(17)
        head = CategoricalSubsetHead(16, speaker_capacity=4).eval()
        frames = torch.randn(2, 7, 16)
        tokens = torch.randn(2, 7, 4, 16)
        permutation = torch.tensor([2, 0, 3, 1])
        inverse = permutation.argsort()
        original = head(frames, tokens)
        permuted = head(frames, tokens.index_select(2, permutation))
        restored_marginals = permuted.marginals.index_select(2, inverse)
        torch.testing.assert_close(original.marginals, restored_marginals)
        torch.testing.assert_close(
            original.probabilities[..., 0], permuted.probabilities[..., 0]
        )

    def test_global_memory_selects_one_complete_k_hypothesis(self) -> None:
        from model.architecture import GlobalSpeakerMemory

        torch.manual_seed(23)
        memory = GlobalSpeakerMemory(
            dimension=16,
            speaker_capacity=4,
            exemplars_per_speaker=2,
            slot_iterations=2,
            sinkhorn_iterations=3,
        )
        observations = torch.randn(2, 8, 16, requires_grad=True)
        mask = torch.tensor(
            [[True] * 8, [True] * 6 + [False] * 2], dtype=torch.bool
        )
        windows = torch.tensor(
            [[0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 0, 0]]
        )
        selected_count = torch.tensor([2, 3])
        output = memory(observations, mask, windows, selected_count)
        self.assertEqual(tuple(output.count_logits.shape), (2, 4))
        self.assertEqual(output.selected_count.tolist(), [2, 3])
        torch.testing.assert_close(
            output.assignment[0, :, 2:], torch.zeros_like(output.assignment[0, :, 2:])
        )
        torch.testing.assert_close(
            output.assignment[1, :, 3:], torch.zeros_like(output.assignment[1, :, 3:])
        )
        loss = (
            output.count_logits.square().mean()
            + output.assignment.square().mean()
            + output.profiles.square().mean()
        )
        loss.backward()
        self.assertIsNotNone(observations.grad)
        self.assertTrue(torch.isfinite(observations.grad).all())

    def test_exact_global_assignment_rejects_excess_local_tracks(self) -> None:
        from model.architecture import GlobalSpeakerMemory

        torch.manual_seed(29)
        memory = GlobalSpeakerMemory(
            dimension=16,
            speaker_capacity=4,
            exemplars_per_speaker=2,
            slot_iterations=2,
            sinkhorn_iterations=3,
        ).eval()
        observations = torch.randn(1, 5, 16)
        mask = torch.ones(1, 5, dtype=torch.bool)
        windows = torch.zeros(1, 5, dtype=torch.long)
        output = memory(
            observations,
            mask,
            windows,
            selection_count=torch.tensor([2]),
        )
        row_mass = output.assignment[0, :, :2].sum(dim=1)
        torch.testing.assert_close(
            row_mass + output.rejection_probability[0],
            torch.ones_like(row_mass),
        )
        self.assertTrue((output.assignment[0, :, :2].sum(dim=0) <= 1).all())
        self.assertEqual(int(output.rejection_probability[0].sum().item()), 3)

    def test_recurrent_curriculum_uses_every_window_through_1600_seconds(self) -> None:
        from scripts.train_global_speaker_memory import (
            TrainingError,
            recurrent_window_starts,
            validate_recipe_contract,
        )

        expected = {64: 1, 256: 5, 1024: 21, 1600: 33}
        for seconds, window_count in expected.items():
            starts = recurrent_window_starts(seconds * 50)
            self.assertEqual(len(starts), window_count)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + 3200, seconds * 50)
        recipe = json.loads(
            (
                EXPERIMENT
                / "configs"
                / "global_memory_eend_vc_recipe.json"
            ).read_text()
        )
        validate_recipe_contract(recipe)
        recipe["training"]["truncatedBackpropagationWindows"] = 3
        with self.assertRaises(TrainingError):
            validate_recipe_contract(recipe)

    def test_curriculum_dataset_preserves_float16_host_frames(self) -> None:
        from scripts.train_global_speaker_memory import CurriculumDataset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            recording_id = "synthetic"
            frame_count = 3200
            payload = {
                "architectureId": "mask_global_memory_eend_vc_v1",
                "frames": torch.randn(frame_count, 256, dtype=torch.float16),
                "frameTimes": torch.arange(frame_count, dtype=torch.float64) / 50,
                "localObservations": torch.randn(2, 256, dtype=torch.float16),
                "observationWindowIds": torch.tensor([0, 0]),
                "observationWindowStartSeconds": torch.tensor(
                    [0.0, 0.0], dtype=torch.float64
                ),
                "referenceActivity": torch.zeros(
                    frame_count, 10, dtype=torch.uint8
                ),
                "referenceFrameMask": torch.ones(frame_count, dtype=torch.bool),
                "referenceSpeakerCount": 2,
                "observationReferenceSpeakers": torch.tensor([0, 1]),
                "observationReferenceMask": torch.tensor([True, True]),
            }
            payload["referenceActivity"][:1600, 0] = 1
            payload["referenceActivity"][1600:, 1] = 1
            torch.save(payload, cache / f"{recording_id}.pt")
            manifest = root / "curriculum.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "recordingId": recording_id,
                        "curriculumSeconds": 64,
                        "offsetSeconds": 0,
                        "durationSeconds": 64,
                    }
                )
                + "\n"
            )
            row = CurriculumDataset(manifest, cache, 64)[0]
            self.assertEqual(row["frames"].dtype, torch.float16)
            self.assertEqual(tuple(row["frames"].shape), (1, 3200, 256))

    def test_truncated_recurrent_objective_backpropagates_a_four_window_block(self) -> None:
        from torch import nn

        from model.architecture import FullSpeakerResegmenter, GlobalSpeakerMemory
        from scripts.train_global_speaker_memory import objective

        class TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.memory = GlobalSpeakerMemory(
                    dimension=16,
                    speaker_capacity=10,
                    exemplars_per_speaker=2,
                    slot_iterations=1,
                    sinkhorn_iterations=2,
                )
                self.resegmenter = FullSpeakerResegmenter(
                    dimension=16,
                    speaker_capacity=10,
                    exemplars_per_speaker=2,
                    attention_heads=4,
                    speaker_axis_layers=1,
                    dropout=0.0,
                )

        torch.manual_seed(31)
        model = TinyModel()
        frames = torch.randn(1, 5, 12, 16)
        reference = torch.zeros(1, 5, 12, 10)
        reference[:, :, :6, 0] = 1
        reference[:, :, 6:, 1] = 1
        state_mask = torch.zeros(1, 5, 12, dtype=torch.bool)
        state_mask[:, 1:, :4] = True
        batch = {
            "frames": frames,
            "referenceActivity": reference,
            "referenceFrameMask": torch.ones(1, 5, 12, dtype=torch.bool),
            "profileFusionWeights": torch.full((1, 5, 12), 0.2),
            "stateFrameMask": state_mask,
            "referenceSpeakerCount": torch.tensor([2]),
            "observations": torch.randn(1, 10, 16),
            "observationMask": torch.ones(1, 10, dtype=torch.bool),
            "observationReferenceMask": torch.ones(1, 10, dtype=torch.bool),
            "observationReferenceSpeakers": torch.tensor(
                [[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]]
            ),
            "windowIds": torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]]),
        }
        loss, metrics = objective(model, batch, training=True)
        self.assertEqual(metrics["sequenceWindows"], 5.0)
        self.assertEqual(metrics["gradientWindows"], 4.0)
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_every_frozen_profile_corruption_is_differentiable(self) -> None:
        from scripts.train_global_speaker_memory import (
            PROFILE_CORRUPTIONS,
            corrupt_profiles,
        )

        torch.manual_seed(37)
        profiles = torch.randn(1, 10, 4, 16, requires_grad=True)
        corrupted = corrupt_profiles(
            profiles,
            torch.tensor([5]),
            forced_corruptions=PROFILE_CORRUPTIONS,
        )
        self.assertEqual(corrupted.shape, profiles.shape)
        self.assertTrue(torch.isfinite(corrupted).all())
        corrupted.square().mean().backward()
        self.assertIsNotNone(profiles.grad)
        self.assertTrue(torch.isfinite(profiles.grad).all())

    def test_observation_rejection_loss_supervises_true_and_false_tracks(self) -> None:
        from model.losses import observation_rejection_loss

        good = observation_rejection_loss(
            torch.tensor([[0.001, 0.999]]),
            torch.tensor([[True, True]]),
            torch.tensor([[True, False]]),
        )
        reversed_prediction = observation_rejection_loss(
            torch.tensor([[0.999, 0.001]]),
            torch.tensor([[True, True]]),
            torch.tensor([[True, False]]),
        )
        self.assertLess(float(good), 0.01)
        self.assertGreater(float(reversed_prediction), 5.0)


if __name__ == "__main__":
    unittest.main()
