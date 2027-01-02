import unittest

import torch

from frontend import (
    AudioToThreeChannelMel,
    RawAudioDigitSenseFrontend,
    quantize_audio_to_int16,
)
from model import SILENCE_CLASS_INDEX, TARGET_LENGTH


class DigitSenseFrontendTests(unittest.TestCase):
    def test_raw_audio_frontend_matches_training_features(self):
        generator = torch.Generator().manual_seed(42)
        waveform = torch.randn(2, TARGET_LENGTH, generator=generator) * 0.1
        waveform = waveform.clamp(-1.0, 1.0)
        training = AudioToThreeChannelMel(augment=False).eval()
        exported = RawAudioDigitSenseFrontend().eval()

        with torch.inference_mode():
            expected = training(quantize_audio_to_int16(waveform))
            actual = exported(waveform)

        self.assertEqual(tuple(actual.shape), (2, 3, 64, 63))
        self.assertLess((actual - expected).abs().max().item(), 1e-4)

    def test_silence_class_is_unchanged_by_training_augmentations(self):
        waveform = torch.randint(
            -3000, 3000, (2, TARGET_LENGTH), dtype=torch.int16
        )
        targets = torch.tensor([SILENCE_CLASS_INDEX, 0])
        noise = torch.full((1, TARGET_LENGTH), 5000, dtype=torch.int16)
        frontend = AudioToThreeChannelMel(
            noise_bank={"ambient": noise, "speech": noise}
        )
        reference = AudioToThreeChannelMel(augment=False).eval()

        with torch.inference_mode():
            untouched = reference(waveform)
            augmented = frontend.train()(waveform, targets)

        torch.testing.assert_close(augmented[:1], untouched[:1], rtol=0, atol=0)

    def test_eval_frontend_is_deterministic_even_with_targets(self):
        waveform = torch.randint(
            -3000, 3000, (2, TARGET_LENGTH), dtype=torch.int16
        )
        frontend = AudioToThreeChannelMel().eval()
        targets = torch.tensor([0, SILENCE_CLASS_INDEX])

        with torch.inference_mode():
            first = frontend(waveform, targets)
            second = frontend(waveform, targets)

        torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
