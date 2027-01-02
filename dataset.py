"""Download, normalize, and load the DigitSense v5.0 preview datasets."""

import json
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import (
    NUM_CLASSES,
    NUM_DIGIT_CLASSES,
    SILENCE_CLASS_INDEX,
    UNKNOWN_CLASS_INDEX,
)

DATA_DIR = Path("data")
AUDIO_DIR = DATA_DIR / "AudioMNIST"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
CHIME_DIR = DATA_DIR / "CHiME3" / "backgrounds"
DOWNLOAD_DIR = DATA_DIR / ".downloads"

SAMPLE_RATE = 16000
TARGET_LENGTH = SAMPLE_RATE
BATCH_SIZE = 64
SEED = 42

AUDIOMNIST_REPOSITORY = "https://github.com/soerenab/AudioMNIST.git"
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_ARCHIVE = DOWNLOAD_DIR / "dev-clean.tar.gz"
CHIME_API_URL = (
    "https://huggingface.co/api/datasets/chimechallenge/"
    "chime3-background-noise/tree/main?recursive=true&expand=true&limit=100"
)
CHIME_FILE_BASE_URL = (
    "https://huggingface.co/datasets/chimechallenge/chime3-background-noise/"
    "resolve/main/"
)
CHIME_CHANNEL = "CH1"
CHIME_EXPECTED_FILES = 17

CLASS_NAMES = tuple(str(digit) for digit in range(NUM_DIGIT_CLASSES)) + (
    "_silence_",
    "_unknown_",
)
DIGIT_TRANSCRIPT_TOKENS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    *(str(digit) for digit in range(NUM_DIGIT_CLASSES)),
}
AUDIO_FILENAME = re.compile(r"^(?P<digit>[0-9])_(?P<speaker>\d{2})_(?P<index>\d+)$")
CHIME_FILENAME = re.compile(
    r"^BGD_(?P<session>\d{6}_\d{3})_(?P<environment>[A-Z]+)\.CH1\.wav$"
)

TEST_SPEAKERS = {"01", "02", "07", "28", "47"}
VAL_SPEAKERS = {"03", "04", "05", "12", "26"}
_RESAMPLERS = {}


def _download_http_files(downloads, destination_dir):
    """Fetch URL/name/size tuples with aria2c first and urllib as fallback."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        (url, Path(destination_dir) / filename, expected_size, min_size)
        for url, filename, expected_size, min_size in downloads
        if not (
            (Path(destination_dir) / filename).is_file()
            and (
                (
                    expected_size is not None
                    and (Path(destination_dir) / filename).stat().st_size
                    == expected_size
                )
                or (
                    expected_size is None
                    and (Path(destination_dir) / filename).stat().st_size
                    >= min_size
                )
            )
        )
    ]
    if not pending:
        return

    aria2c = shutil.which("aria2c")
    aria2_failed = False
    if aria2c:
        command = [
            aria2c,
            "-x",
            "16",
            "-s",
            "16",
            "-j",
            "4",
            "--continue=true",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--file-allocation=none",
            "-d",
            str(destination_dir),
        ]
        command.extend(url for url, _, _, _ in pending)
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            aria2_failed = True
            print(f"[!] aria2c download failed ({exc}); retrying with urllib.")
    else:
        print("[*] aria2c not found; downloading with urllib.")

    for url, destination, expected_size, min_size in pending:
        file_is_valid = destination.is_file() and (
            (
                expected_size is not None
                and destination.stat().st_size == expected_size
            )
            or (
                expected_size is None and destination.stat().st_size >= min_size
            )
        )
        if file_is_valid and not (aria2_failed and expected_size is None):
            continue
        try:
            urllib.request.urlretrieve(url, destination)
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(f"Unable to download {url}: {exc}") from exc
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(f"Download produced an empty file: {destination}")
        if expected_size is not None and destination.stat().st_size != expected_size:
            raise RuntimeError(
                f"Downloaded size mismatch for {destination}: expected "
                f"{expected_size} bytes, got {destination.stat().st_size}."
            )
        if expected_size is None and destination.stat().st_size < min_size:
            raise RuntimeError(
                f"Downloaded file is too small: {destination} "
                f"({destination.stat().st_size} bytes)."
            )


def _audio_mnist_meta(file_path):
    match = AUDIO_FILENAME.fullmatch(Path(file_path).stem)
    if match is None:
        return None
    speaker = match.group("speaker")
    if not 1 <= int(speaker) <= 60:
        return None
    return int(match.group("digit")), speaker


def _move_audio_mnist_files(source_root):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [
        path
        for path in Path(source_root).rglob("*.wav")
        if _audio_mnist_meta(path) is not None
    ]
    moved = 0
    for source in candidates:
        _, speaker = _audio_mnist_meta(source)
        destination_dir = AUDIO_DIR / speaker
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / source.name
        if source.resolve() == destination.resolve():
            continue
        if destination.exists():
            raise FileExistsError(
                f"Cannot normalize AudioMNIST: both '{source}' and "
                f"'{destination}' contain '{source.name}'."
            )
        shutil.move(str(source), str(destination))
        moved += 1
    return moved


def _normalize_audio_mnist_layout():
    """Move nested or legacy speaker folders into data/AudioMNIST/<speaker>/."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    _move_audio_mnist_files(AUDIO_DIR)

    # Older checkouts placed speaker folders directly below data/.
    for child in list(DATA_DIR.iterdir()) if DATA_DIR.exists() else []:
        if not child.is_dir() or re.fullmatch(r"\d{2}", child.name) is None:
            continue
        if not 1 <= int(child.name) <= 60:
            continue
        for audio_path in list(child.glob("*.wav")):
            meta = _audio_mnist_meta(audio_path)
            if meta is not None and meta[1] == child.name:
                _move_audio_mnist_files(child)
                break


def _download_audio_mnist():
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError(
            "AudioMNIST WAV files are missing and Git is not installed. "
            f"Install Git or clone {AUDIOMNIST_REPOSITORY}."
        )

    print("[*] Cloning AudioMNIST and checking out its data directory...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audiomnist-") as temporary_directory:
        repository_path = Path(temporary_directory) / "AudioMNIST"
        try:
            subprocess.run(
                [
                    git,
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    AUDIOMNIST_REPOSITORY,
                    str(repository_path),
                ],
                check=True,
            )
            subprocess.run(
                [git, "-C", str(repository_path), "sparse-checkout", "set", "data"],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                f"Unable to clone AudioMNIST from {AUDIOMNIST_REPOSITORY}: {exc}"
            ) from exc

        source_data = repository_path / "data"
        if not source_data.is_dir():
            raise FileNotFoundError(
                f"The cloned AudioMNIST repository has no data directory: "
                f"{source_data}"
            )
        if _move_audio_mnist_files(source_data) == 0:
            raise FileNotFoundError(
                "The AudioMNIST checkout contained no files matching "
                "<digit>_<speaker>_<index>.wav."
            )
    print(f"[+] AudioMNIST normalized under {AUDIO_DIR}.")


def _find_audio_files():
    _normalize_audio_mnist_layout()
    files = sorted(AUDIO_DIR.glob("[0-9][0-9]/*.wav"))
    files = [path for path in files if _audio_mnist_meta(path) is not None]
    if not files:
        _download_audio_mnist()
        _normalize_audio_mnist_layout()
        files = sorted(AUDIO_DIR.glob("[0-9][0-9]/*.wav"))
        files = [path for path in files if _audio_mnist_meta(path) is not None]
    if not files:
        raise FileNotFoundError(f"No AudioMNIST WAV files found in '{AUDIO_DIR}'.")
    return files


def _get_resampler(orig_freq):
    if orig_freq not in _RESAMPLERS:
        _RESAMPLERS[orig_freq] = torchaudio.transforms.Resample(
            orig_freq=orig_freq, new_freq=SAMPLE_RATE
        )
    return _RESAMPLERS[orig_freq]


def _normalize_waveform(waveform):
    rms = waveform.square().mean().sqrt()
    gain = (0.1 / rms.clamp_min(1e-6)).clamp(0.1, 10.0)
    return (waveform * gain).clamp(-0.99, 0.99)


def _mono_16k(file_path):
    waveform, sample_rate = torchaudio.load(file_path)
    if waveform.ndim != 2 or waveform.shape[0] == 0:
        raise ValueError(f"Audio file '{file_path}' has an invalid waveform shape.")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        waveform = _get_resampler(sample_rate)(waveform)
    return waveform.squeeze(0).contiguous()


def _fit_clip(waveform, crop_start=0, normalize=True):
    if waveform.numel() > TARGET_LENGTH:
        crop_start = min(max(0, crop_start), waveform.numel() - TARGET_LENGTH)
        waveform = waveform[crop_start : crop_start + TARGET_LENGTH]
    elif waveform.numel() < TARGET_LENGTH:
        waveform = torch.nn.functional.pad(
            waveform, (0, TARGET_LENGTH - waveform.numel())
        )
    if normalize:
        waveform = _normalize_waveform(waveform)
    return waveform.contiguous()


def _to_int16(waveform):
    return torch.round(waveform.clamp(-1.0, 1.0) * 32767).to(torch.int16)


def _download_librispeech():
    if any(LIBRISPEECH_DIR.rglob("*.trans.txt")):
        return

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print("[*] Preparing LibriSpeech dev-clean (~322 MiB) for Unknown examples...")
    _download_http_files(
        [
            (
                LIBRISPEECH_URL,
                LIBRISPEECH_ARCHIVE.name,
                None,
                100 * 1024 * 1024,
            )
        ],
        DOWNLOAD_DIR,
    )
    try:
        with tarfile.open(LIBRISPEECH_ARCHIVE, "r:gz") as archive:
            try:
                archive.extractall(DATA_DIR, filter="data")
            except TypeError:
                archive.extractall(DATA_DIR)
    except (OSError, tarfile.TarError) as exc:
        LIBRISPEECH_ARCHIVE.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unable to extract LibriSpeech archive '{LIBRISPEECH_ARCHIVE}': {exc}"
        ) from exc

    if not any(LIBRISPEECH_DIR.rglob("*.trans.txt")):
        raise FileNotFoundError(
            f"LibriSpeech extraction did not create transcripts under "
            f"'{LIBRISPEECH_DIR}'."
        )
    LIBRISPEECH_ARCHIVE.unlink(missing_ok=True)


def _download_chime_listing():
    entries = []
    next_url = CHIME_API_URL
    visited_urls = set()
    while next_url:
        if next_url in visited_urls:
            raise RuntimeError("CHiME-3 dataset index returned a pagination loop.")
        visited_urls.add(next_url)
        request = urllib.request.Request(
            next_url,
            headers={"User-Agent": "DigitSense dataset downloader"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                page_entries = json.load(response)
                link_header = response.headers.get("Link", "")
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unable to list CHiME-3 noise files: {exc}") from exc
        if not isinstance(page_entries, list):
            raise RuntimeError("CHiME-3 dataset index returned an invalid page.")
        entries.extend(page_entries)

        next_url = None
        for link in link_header.split(","):
            target, *parameters = link.split(";")
            if not any(
                re.fullmatch(r'\s*rel\s*=\s*"?next"?\s*', parameter)
                for parameter in parameters
            ):
                continue
            target = target.strip()
            if not (target.startswith("<") and target.endswith(">")):
                raise RuntimeError(
                    "CHiME-3 dataset index returned an invalid pagination link."
                )
            next_url = target[1:-1]
            parsed_url = urllib.parse.urlparse(next_url)
            if (
                parsed_url.scheme != "https"
                or parsed_url.netloc != "huggingface.co"
                or parsed_url.path
                != "/api/datasets/chimechallenge/chime3-background-noise/tree/main"
            ):
                raise RuntimeError(
                    "CHiME-3 dataset index returned an unexpected pagination URL."
                )
            break

    downloads = []
    for entry in entries:
        path = entry.get("path", "")
        filename = Path(path).name
        if entry.get("type") == "file" and filename.endswith(f".{CHIME_CHANNEL}.wav"):
            url = CHIME_FILE_BASE_URL + urllib.parse.quote(path, safe="/")
            downloads.append((url, filename, entry.get("size"), 1))

    if len(downloads) != CHIME_EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {CHIME_EXPECTED_FILES} CHiME-3 {CHIME_CHANNEL} recordings, "
            f"found {len(downloads)} from the dataset index."
        )
    return downloads


def _normalize_chime_layout():
    CHIME_DIR.mkdir(parents=True, exist_ok=True)
    nested_files = [
        path
        for path in CHIME_DIR.rglob(f"*.{CHIME_CHANNEL}.wav")
        if path.parent != CHIME_DIR
    ]
    for source in nested_files:
        destination = CHIME_DIR / source.name
        if destination.exists():
            raise FileExistsError(
                f"Cannot normalize CHiME-3: duplicate file '{source.name}'."
            )
        shutil.move(str(source), str(destination))


def _ensure_chime():
    _normalize_chime_layout()
    files = sorted(
        path
        for path in CHIME_DIR.glob(f"*.{CHIME_CHANNEL}.wav")
        if path.is_file() and path.stat().st_size > 0
    )
    if len(files) == CHIME_EXPECTED_FILES:
        return files

    print("[*] Downloading the CHiME-3 background-only recordings (one channel)...")
    downloads = _download_chime_listing()
    _download_http_files(downloads, CHIME_DIR)
    _normalize_chime_layout()
    files = sorted(
        path
        for path in CHIME_DIR.glob(f"*.{CHIME_CHANNEL}.wav")
        if path.is_file() and path.stat().st_size > 0
    )
    if len(files) != CHIME_EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {CHIME_EXPECTED_FILES} normalized CHiME-3 recordings in "
            f"'{CHIME_DIR}', found {len(files)}."
        )
    return files


def _has_digit_transcript(text):
    tokens = set(re.findall(r"[a-z]+|\d+", text.lower()))
    return bool(tokens.intersection(DIGIT_TRANSCRIPT_TOKENS))


def _librispeech_entries():
    entries = []
    for transcript_path in sorted(LIBRISPEECH_DIR.rglob("*.trans.txt")):
        speaker = transcript_path.parent.parent.name
        with transcript_path.open("r", encoding="utf-8") as transcript_file:
            for line_number, line in enumerate(transcript_file, start=1):
                fields = line.strip().split(maxsplit=1)
                if len(fields) != 2:
                    raise ValueError(
                        f"Malformed LibriSpeech transcript at "
                        f"{transcript_path}:{line_number}."
                    )
                utterance_id, text = fields
                audio_path = transcript_path.parent / f"{utterance_id}.flac"
                if not audio_path.is_file():
                    raise FileNotFoundError(
                        f"LibriSpeech transcript has no audio file: {audio_path}"
                    )
                if not _has_digit_transcript(text):
                    entries.append((speaker, utterance_id, audio_path))
    if not entries:
        raise ValueError(
            f"No digit-free LibriSpeech utterances found in '{LIBRISPEECH_DIR}'."
        )
    return entries


def _speaker_splits(speakers):
    shuffled = sorted(speakers)
    random.Random(SEED).shuffle(shuffled)
    if len(shuffled) < 3:
        raise ValueError("A speaker-disjoint split requires at least three speakers.")
    test_count = max(1, round(len(shuffled) * 0.15))
    val_count = max(1, round(len(shuffled) * 0.15))
    if test_count + val_count >= len(shuffled):
        test_count = 1
        val_count = 1
    train_end = len(shuffled) - test_count - val_count
    return {
        **{speaker: "train" for speaker in shuffled[:train_end]},
        **{
            speaker: "validation"
            for speaker in shuffled[train_end : train_end + val_count]
        },
        **{speaker: "test" for speaker in shuffled[train_end + val_count :]},
    }


def _build_unknown_examples(limit_by_split):
    entries = _librispeech_entries()
    speaker_split = _speaker_splits({speaker for speaker, _, _ in entries})
    grouped = defaultdict(lambda: defaultdict(list))
    for speaker, utterance_id, audio_path in entries:
        grouped[speaker_split[speaker]][speaker].append((utterance_id, audio_path))

    rng = random.Random(SEED)
    examples = {split: [] for split in ("train", "validation", "test")}
    for split, speaker_groups in grouped.items():
        speaker_queues = {}
        for speaker, utterances in speaker_groups.items():
            rng.shuffle(utterances)
            speaker_queues[speaker] = utterances
        speakers = sorted(speaker_queues)
        rng.shuffle(speakers)

        while len(examples[split]) < limit_by_split[split]:
            added = False
            for speaker in speakers:
                queue = speaker_queues[speaker]
                if not queue:
                    continue
                utterance_id, audio_path = queue.pop()
                waveform = _mono_16k(audio_path)
                max_start = max(0, waveform.numel() - TARGET_LENGTH)
                crop_rng = random.Random(f"{SEED}:{utterance_id}")
                crop_start = crop_rng.randint(0, max_start) if max_start else 0
                clip = _fit_clip(waveform, crop_start=crop_start)
                examples[split].append((_to_int16(clip), UNKNOWN_CLASS_INDEX))
                added = True
                if len(examples[split]) >= limit_by_split[split]:
                    break
            if not added:
                break

    for split, split_examples in examples.items():
        if not split_examples:
            raise RuntimeError(
                f"LibriSpeech produced no digit-free Unknown clips for '{split}'."
            )
        print(
            f"[+] LibriSpeech {split}: {len(split_examples)} digit-free "
            "one-second Unknown clips."
        )
    return examples


def _split_chime_files(files):
    sessions = defaultdict(list)
    for path in files:
        match = CHIME_FILENAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected CHiME-3 filename: {path.name}")
        sessions[match.group("session")].append(path)

    session_ids = sorted(sessions)
    random.Random(SEED).shuffle(session_ids)
    if len(session_ids) < 3:
        raise ValueError("A session-disjoint split requires at least three sessions.")
    test_count = max(1, round(len(session_ids) * 0.15))
    val_count = max(1, round(len(session_ids) * 0.15))
    if test_count + val_count >= len(session_ids):
        test_count = 1
        val_count = 1
    train_end = len(session_ids) - test_count - val_count
    session_split = {
        **{session: "train" for session in session_ids[:train_end]},
        **{
            session: "validation"
            for session in session_ids[train_end : train_end + val_count]
        },
        **{session: "test" for session in session_ids[train_end + val_count :]},
    }
    split_files = {"train": [], "validation": [], "test": []}
    for session, paths in sessions.items():
        split_files[session_split[session]].extend(paths)
    return split_files


def _build_silence_examples(files, limit_by_split):
    split_files = _split_chime_files(files)
    examples = {split: [] for split in ("train", "validation", "test")}
    rng = random.Random(SEED)

    for split, paths in split_files.items():
        chunks_by_file = []
        for path in paths:
            waveform = _mono_16k(path)
            chunks = [
                waveform[start : start + TARGET_LENGTH]
                for start in range(0, waveform.numel() - TARGET_LENGTH + 1, TARGET_LENGTH)
            ]
            rng.shuffle(chunks)
            chunks_by_file.append(chunks)

        while len(examples[split]) < limit_by_split[split]:
            added = False
            for chunks in chunks_by_file:
                if not chunks:
                    continue
                clip = _normalize_waveform(chunks.pop())
                clip = clip * rng.uniform(0.1, 1.0)
                examples[split].append(
                    (_to_int16(clip), SILENCE_CLASS_INDEX)
                )
                added = True
                if len(examples[split]) >= limit_by_split[split]:
                    break
            if not added:
                break

    for split, split_examples in examples.items():
        if not split_examples:
            raise RuntimeError(
                f"CHiME-3 produced no background clips for '{split}'."
            )
        print(
            f"[+] CHiME-3 {split}: {len(split_examples)} one-second "
            "background/Silence clips."
        )
    return examples


class DigitSenseDataset(Dataset):
    """One-second int16 clips and optional train-split-only real-noise pools."""

    def __init__(self, examples, include_noise_bank=False):
        if not examples:
            raise ValueError("A dataset split cannot be empty.")
        self.waveforms = torch.stack([waveform for waveform, _ in examples])
        self.targets = torch.tensor(
            [label for _, label in examples], dtype=torch.long
        )
        if torch.any(self.targets < 0) or torch.any(self.targets >= NUM_CLASSES):
            raise ValueError("A dataset label is outside the configured class range.")
        self.noise_bank = None
        if include_noise_bank:
            self.noise_bank = self._build_noise_bank()

    def _build_noise_bank(self):
        pools = {}
        pool_limits = {
            "ambient": (SILENCE_CLASS_INDEX, 256),
            "speech": (UNKNOWN_CLASS_INDEX, 512),
        }
        generator = torch.Generator().manual_seed(SEED)
        for name, (class_index, limit) in pool_limits.items():
            indices = torch.nonzero(
                self.targets == class_index, as_tuple=False
            ).flatten()
            if indices.numel() == 0:
                raise ValueError(
                    f"The training split has no {CLASS_NAMES[class_index]} "
                    f"examples for its {name} noise pool."
                )
            if indices.numel() > limit:
                selected = torch.randperm(
                    indices.numel(), generator=generator
                )[:limit]
                indices = indices[selected]
            pools[name] = self.waveforms[indices].clone()
        return pools

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.waveforms[index], self.targets[index]


def _audio_mnist_examples():
    digit_examples = {"train": [], "validation": [], "test": []}
    digit_counts = {split: Counter() for split in digit_examples}
    for file_path in _find_audio_files():
        digit, speaker = _audio_mnist_meta(file_path)
        if speaker in TEST_SPEAKERS:
            split = "test"
        elif speaker in VAL_SPEAKERS:
            split = "validation"
        else:
            split = "train"
        digit_examples[split].append(
            (_to_int16(_fit_clip(_mono_16k(file_path))), digit)
        )
        digit_counts[split][digit] += 1

    for split, counts in digit_counts.items():
        missing = set(range(NUM_DIGIT_CLASSES)) - set(counts)
        if missing:
            raise ValueError(
                f"AudioMNIST split '{split}' is missing digit classes: "
                f"{sorted(missing)}."
            )
    return digit_examples, digit_counts


def create_datasets():
    """Provision all sources and return speaker/session-disjoint train/val/test sets."""
    digit_examples, digit_counts = _audio_mnist_examples()
    limit_by_split = {
        split: min(digit_counts[split].values()) for split in digit_examples
    }
    _download_librispeech()
    unknown_examples = _build_unknown_examples(limit_by_split)
    silence_examples = _build_silence_examples(_ensure_chime(), limit_by_split)

    datasets = {}
    for split in ("train", "validation", "test"):
        examples = (
            digit_examples[split]
            + unknown_examples[split]
            + silence_examples[split]
        )
        random.Random(f"{SEED}:{split}").shuffle(examples)
        datasets[split] = DigitSenseDataset(
            examples, include_noise_bank=(split == "train")
        )
        counts = Counter(datasets[split].targets.tolist())
        print(
            f"[+] {split}: "
            + ", ".join(
                f"{CLASS_NAMES[label]}={counts.get(label, 0)}"
                for label in range(NUM_CLASSES)
            )
        )

    return datasets["train"], datasets["validation"], datasets["test"]


def create_audiomnist_dataloaders():
    """Return digit-only loaders for evaluating historical v4 checkpoints."""
    digit_examples, _ = _audio_mnist_examples()
    datasets = {
        split: DigitSenseDataset(examples)
        for split, examples in digit_examples.items()
    }
    return (
        DataLoader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(SEED),
        ),
        DataLoader(
            datasets["validation"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
        DataLoader(
            datasets["test"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
    )


def create_dataloaders():
    train_dataset, val_dataset, test_dataset = create_datasets()
    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(SEED)
    class_counts = torch.bincount(train_dataset.targets, minlength=NUM_CLASSES)
    if torch.any(class_counts == 0):
        raise ValueError(
            "The training split must contain examples for all 12 classes."
        )
    sample_weights = 1.0 / class_counts[train_dataset.targets].float()
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        pin_memory=pin_memory,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_dataset, val_dataset, test_dataset = create_datasets()
    print(f"DigitSense v5.0 preview has {NUM_CLASSES} classes at {SAMPLE_RATE} Hz.")
    print(f"Train split: {len(train_dataset)} samples")
    print(f"Validation split: {len(val_dataset)} samples")
    print(f"Test split: {len(test_dataset)} samples")
