import unittest
from unittest import mock

import torch

from benchmarks.benchmark_models import (
    EvaluationSample,
    LegacyAudioFeatures,
    VERSION_SPECS,
    load_legacy_model,
    score_dataset,
)
from model import LegacySpokenDigitCNN


class CrossVersionBenchmarkTests(unittest.TestCase):
    def test_strictly_loads_one_channel_batchnorm_checkpoint(self):
        source = LegacySpokenDigitCNN(num_classes=10)
        source.conv1[0] = torch.nn.Conv2d(1, 16, kernel_size=3, padding=1)
        source.conv1[1] = torch.nn.BatchNorm2d(16)
        source.conv2[1] = torch.nn.BatchNorm2d(32)
        source.conv3[1] = torch.nn.BatchNorm2d(64)

        model = load_legacy_model(source.state_dict()).eval()

        self.assertEqual(model.conv1[0].in_channels, 1)
        self.assertIsInstance(model.conv1[1], torch.nn.BatchNorm2d)
        with torch.inference_mode():
            logits = model(torch.zeros(2, 1, 64, 32))
        self.assertEqual(tuple(logits.shape), (2, 10))

    def test_v32_frontend_uses_63_frames_after_resampling_to_8khz(self):
        spec = next(spec for spec in VERSION_SPECS if spec.name == "v3.2")
        frontend = LegacyAudioFeatures(spec).eval()

        with torch.inference_mode():
            features = frontend(torch.zeros(2, 16000))

        self.assertEqual(tuple(features.shape), (2, 3, 64, 63))

    @mock.patch("benchmarks.benchmark_models._predict_probabilities")
    def test_top1_score_does_not_apply_web_confidence_threshold(self, predict):
        probabilities = torch.zeros(1, 12)
        probabilities[0, 0] = 0.55
        probabilities[0, 11] = 0.45
        predict.return_value = probabilities
        sample = EvaluationSample(
            sample_id="personal_recordings/0/recording_01.m4a",
            label=0,
            windows=torch.zeros(1, 16000),
            source="Personal recordings",
        )

        result = score_dataset(
            model=None,
            frontend=None,
            spec=next(spec for spec in VERSION_SPECS if spec.name == "v5.0"),
            samples=[sample],
            device=torch.device("cpu"),
            batch_size=1,
        )

        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["accuracy"], 1.0)

    @mock.patch("benchmarks.benchmark_models._predict_probabilities")
    def test_multiple_windows_are_averaged_to_one_recording_prediction(self, predict):
        probabilities = torch.zeros(2, 12)
        probabilities[0, 0] = 0.8
        probabilities[0, 1] = 0.2
        probabilities[1, 0] = 0.1
        probabilities[1, 1] = 0.9
        predict.return_value = probabilities
        sample = EvaluationSample(
            sample_id="personal_recordings/0/recording_01.m4a",
            label=0,
            windows=torch.zeros(2, 16000),
            source="Personal recordings",
        )

        result = score_dataset(
            model=None,
            frontend=None,
            spec=next(spec for spec in VERSION_SPECS if spec.name == "v5.0"),
            samples=[sample],
            device=torch.device("cpu"),
            batch_size=1,
        )

        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["predictions"][0]["predicted_class"], 1)


if __name__ == "__main__":
    unittest.main()
