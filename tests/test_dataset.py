import json
from io import BytesIO
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch

import dataset
from dataset import (
    CHIME_FILENAME,
    DigitSenseDataset,
    _audio_mnist_meta,
    _download_chime_listing,
    _has_digit_transcript,
    _move_audio_mnist_files,
    _split_chime_files,
)
from model import SILENCE_CLASS_INDEX, UNKNOWN_CLASS_INDEX


class FakeResponse(BytesIO):
    def __init__(self, content, link_header=""):
        super().__init__(content)
        self.headers = {"Link": link_header}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return super().__exit__(exc_type, exc_value, traceback)


class DatasetParsingTests(unittest.TestCase):
    def test_real_noise_banks_are_only_attached_when_requested(self):
        examples = [
            (torch.full((16000,), value, dtype=torch.int16), label)
            for value, label in (
                (100, 0),
                (200, SILENCE_CLASS_INDEX),
                (300, UNKNOWN_CLASS_INDEX),
            )
        ]

        train_dataset = DigitSenseDataset(examples, include_noise_bank=True)
        eval_dataset = DigitSenseDataset(examples)

        self.assertEqual(set(train_dataset.noise_bank), {"ambient", "speech"})
        self.assertTrue(torch.all(train_dataset.noise_bank["ambient"] == 200))
        self.assertTrue(torch.all(train_dataset.noise_bank["speech"] == 300))
        self.assertIsNone(eval_dataset.noise_bank)
        self.assertEqual(len(train_dataset[0]), 2)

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

    def test_chime_listing_follows_next_page_link(self):
        def chime_entry(index):
            path = (
                "CHiME3/data/audio/16kHz/backgrounds/"
                f"BGD_150203_{index:03d}_CAF.CH1.wav"
            )
            return {"path": path, "type": "file", "size": 123}

        next_page_url = (
            "https://huggingface.co/api/datasets/chimechallenge/"
            "chime3-background-noise/tree/main?limit=100&cursor=next"
        )
        first_page = [chime_entry(index) for index in range(10, 17)]
        second_page = [chime_entry(index) for index in range(17, 27)]
        responses = [
            FakeResponse(
                json.dumps(first_page).encode(),
                f'<{next_page_url}>; rel="next"',
            ),
            FakeResponse(json.dumps(second_page).encode()),
        ]

        with mock.patch.object(
            dataset.urllib.request, "urlopen", side_effect=responses
        ) as urlopen:
            downloads = _download_chime_listing()

        self.assertEqual(len(downloads), 17)
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(
            urlopen.call_args_list[1].args[0].full_url,
            next_page_url,
        )


if __name__ == "__main__":
    unittest.main()
