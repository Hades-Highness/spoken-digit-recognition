import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import dataset
from dataset import (
    CHIME_FILENAME,
    _audio_mnist_meta,
    _has_digit_transcript,
    _move_audio_mnist_files,
    _split_chime_files,
)


class DatasetParsingTests(unittest.TestCase):
    def test_audio_mnist_metadata_requires_valid_speaker(self):
        self.assertEqual(_audio_mnist_meta(Path("7_03_12.wav")), (7, "03"))
        self.assertIsNone(_audio_mnist_meta(Path("7_61_12.wav")))
        self.assertIsNone(_audio_mnist_meta(Path("not-a-digit.wav")))

    def test_transcript_filter_matches_digit_tokens_not_substrings(self):
        self.assertTrue(_has_digit_transcript("I have one question"))
        self.assertTrue(_has_digit_transcript("there are 2 options"))
        self.assertFalse(_has_digit_transcript("someone is speaking"))

    def test_chime_split_keeps_all_recordings_from_a_session_together(self):
        files = [
            Path(f"BGD_150203_{session:03d}_{environment}.CH1.wav")
            for session in range(10, 16)
            for environment in ("CAF", "BUS")
        ]

        splits = _split_chime_files(files)
        sessions_by_split = {
            split: {
                CHIME_FILENAME.fullmatch(path.name).group("session")
                for path in paths
            }
            for split, paths in splits.items()
        }

        self.assertTrue(all(sessions_by_split.values()))
        self.assertEqual(
            sum(len(paths) for paths in splits.values()),
            len(files),
        )
        self.assertFalse(sessions_by_split["train"] & sessions_by_split["validation"])
        self.assertFalse(sessions_by_split["train"] & sessions_by_split["test"])
        self.assertFalse(sessions_by_split["validation"] & sessions_by_split["test"])

    def test_audio_mnist_files_are_normalized_under_speaker_folder(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "checkout" / "data" / "01" / "7_01_12.wav"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"wav")
            normalized = root / "normalized"

            with mock.patch.object(dataset, "AUDIO_DIR", normalized):
                moved = _move_audio_mnist_files(source.parents[2])

            self.assertEqual(moved, 1)
            self.assertTrue((normalized / "01" / source.name).is_file())

    def test_http_download_uses_urllib_when_aria2_is_unavailable(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.bin"
            destination = root / "downloads"
            source.write_bytes(b"dataset")

            with mock.patch.object(dataset.shutil, "which", return_value=None):
                dataset._download_http_files(
                    [(source.as_uri(), source.name, 7, 1)],
                    destination,
                )

            self.assertEqual((destination / source.name).read_bytes(), b"dataset")


if __name__ == "__main__":
    unittest.main()
