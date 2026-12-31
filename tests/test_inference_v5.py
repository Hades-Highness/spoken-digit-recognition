import unittest

import numpy as np
import torch

from model import NUM_CLASSES, PreviewSpokenDigitCNN, SpokenDigitCNN
from preprocessing import AudioProcessingError, prepare_raw_audio_windows


class V5RawAudioWindowTests(unittest.TestCase):
    def test_residual_v5_and_preview_models_return_twelve_logits(self):
        waveform = torch.zeros(1, 16000)
        for model_type in (SpokenDigitCNN, PreviewSpokenDigitCNN):
            with self.subTest(model=model_type.__name__):
                model = model_type(num_classes=NUM_CLASSES).eval()
                with torch.inference_mode():
                    logits = model(waveform)
                self.assertEqual(tuple(logits.shape), (1, NUM_CLASSES))

    def test_short_clip_is_padded_on_the_right_and_normalized(self):
        waveform = np.full(8000, 0.01, dtype=np.float32)

        (window,) = prepare_raw_audio_windows(waveform)

        self.assertEqual(window.shape, (16000,))
        self.assertGreater(window[7999], 0)
        self.assertEqual(window[8000], 0)

    def test_long_clip_windows_cover_the_final_samples(self):
        waveform = np.zeros(2 * 16000 + 123, dtype=np.float32)
        waveform[-1] = 0.001

        windows = prepare_raw_audio_windows(waveform)

        self.assertEqual(len(windows), 5)
        self.assertTrue(all(window.shape == (16000,) for window in windows))
        self.assertFalse(np.any(windows[0]))
        self.assertGreater(windows[-1][-1], 0)

    def test_silence_is_kept_for_the_v5_silence_class(self):
        (window,) = prepare_raw_audio_windows(np.zeros(16000, dtype=np.float32))

        self.assertFalse(np.any(window))

    def test_non_finite_samples_are_rejected(self):
        waveform = np.zeros(16000, dtype=np.float32)
        waveform[10] = np.nan

        with self.assertRaises(AudioProcessingError):
            prepare_raw_audio_windows(waveform)


if __name__ == "__main__":
    unittest.main()
