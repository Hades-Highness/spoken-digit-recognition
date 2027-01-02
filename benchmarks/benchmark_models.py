"""Evaluate released DigitSense checkpoints on shared and real-microphone audio."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import dataset
from frontend import AudioToThreeChannelMel, quantize_audio_to_int16
from model import LegacySpokenDigitCNN, SpokenDigitCNN
from preprocessing import load_audio, prepare_raw_audio_windows

DIGITS = tuple(range(10))
OUTPUT_CLASSES = tuple(range(12))
PERSONAL_RECORDINGS_DIR = REPOSITORY_ROOT / "personal_recordings"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "models_data" / "benchmark_v1_v5"


@dataclass(frozen=True)
class VersionSpec:
    name: str
    checkpoint: str
    sample_rate: int | None = None
    n_fft: int | None = None
    hop_length: int | None = None
    channels: int | None = None
    standardize: bool = False


@dataclass
class EvaluationSample:
    sample_id: str
    label: int
    windows: torch.Tensor
    source: str


VERSION_SPECS = (
    VersionSpec("v1.0", "models/digitsense_v1.0.pth", 8000, 512, 256, 1),
    VersionSpec("v2.0", "models/digitsense_v2.0.pth", 8000, 512, 256, 1),
    VersionSpec("v2.1", "models/digitsense_v2.1.pth", 8000, 512, 256, 1),
    VersionSpec("v2.2", "models/digitsense_v2.2.pth", 8000, 512, 256, 1, True),
    VersionSpec("v3.0", "models/digitsense_v3.0.pth", 8000, 512, 256, 1, True),
    VersionSpec("v3.1", "models/digitsense_v3.1.pth", 8000, 512, 256, 1, True),
    VersionSpec("v3.2", "models/digitsense_v3.2.pth", 8000, 512, 128, 3, True),
    VersionSpec("v4.0", "models/digitsense_v4.0.pth", 16000, 1024, 256, 3, True),
    VersionSpec("v5.0", "models/digitsense_v5.0.pth"),
)


def _checkpoint_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint does not contain a state dictionary: {path}")
    return state


def load_legacy_model(state):
    """Build the old CNN layers from checkpoint tensor shapes, then load strictly."""
    first_weight = state.get("conv1.0.weight")
    output_weight = state.get("classifier.6.weight")
    if first_weight is None or output_weight is None:
        raise ValueError("Legacy checkpoint is missing its input or output layer.")
    if output_weight.shape[0] != 10:
        raise ValueError(
            f"Expected a 10-digit legacy checkpoint, got {output_weight.shape[0]} outputs."
        )

    model = LegacySpokenDigitCNN(num_classes=10)
    first_conv = model.conv1[0]
    if first_weight.shape[1] != first_conv.in_channels:
        model.conv1[0] = torch.nn.Conv2d(
            first_weight.shape[1],
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            dilation=first_conv.dilation,
            groups=first_conv.groups,
            bias=first_conv.bias is not None,
            padding_mode=first_conv.padding_mode,
        )

    for block_index, (block, channels) in enumerate(
        ((model.conv1, 16), (model.conv2, 32), (model.conv3, 64)), start=1
    ):
        prefix = f"conv{block_index}.1"
        if f"{prefix}.running_mean" in state:
            block[1] = torch.nn.BatchNorm2d(channels)
        else:
            block[1] = torch.nn.InstanceNorm2d(
                channels,
                affine=f"{prefix}.weight" in state,
                track_running_stats=False,
            )

    model.load_state_dict(state, strict=True)
    return model


class LegacyAudioFeatures(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.sample_rate = spec.sample_rate
        self.channels = spec.channels
        self.standardize = spec.standardize
        self.resampler = (
            torchaudio.transforms.Resample(16000, spec.sample_rate)
            if spec.sample_rate != 16000
            else None
        )
        self.mel = AT.MelSpectrogram(
            sample_rate=spec.sample_rate,
            n_fft=spec.n_fft,
            hop_length=spec.hop_length,
            n_mels=64,
        )

    def forward(self, waveforms):
        if self.resampler is not None:
            waveforms = self.resampler(waveforms)

        log_mel = torch.log(self.mel(waveforms) + 1e-9)
        if self.channels == 1:
            features = log_mel.unsqueeze(1)
        else:
            delta = AF.compute_deltas(log_mel)
            features = torch.stack(
                (log_mel, delta, AF.compute_deltas(delta)),
                dim=1,
            )

        if self.standardize:
            mean = features.mean(dim=(-2, -1), keepdim=True)
            std = features.std(dim=(-2, -1), keepdim=True)
            features = (features - mean) / (std + 1e-6)
        return features


def load_audiomnist_validation():
    """Load only the existing validation speakers; never trigger a download."""
    audio_dir = dataset.AUDIO_DIR
    if not audio_dir.is_absolute():
        audio_dir = REPOSITORY_ROOT / audio_dir
    paths = sorted(audio_dir.glob("[0-9][0-9]/*.wav"))
    if not paths:
        raise FileNotFoundError(
            f"No local AudioMNIST WAV files found under {dataset.AUDIO_DIR}; "
            "the benchmark does not download datasets."
        )

    samples = []
    speaker_counts = {}
    for path in paths:
        metadata = dataset._audio_mnist_meta(path)
        if metadata is None:
            continue
        digit, speaker = metadata
        if speaker not in dataset.VAL_SPEAKERS:
            continue
        waveform = dataset._fit_clip(dataset._mono_16k(path))
        samples.append(
            EvaluationSample(
                sample_id=path.resolve().relative_to(REPOSITORY_ROOT).as_posix(),
                label=digit,
                windows=waveform.unsqueeze(0),
                source="AudioMNIST validation",
            )
        )
        speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1

    counts = {digit: 0 for digit in DIGITS}
    for sample in samples:
        counts[sample.label] += 1
    if set(speaker_counts) != set(dataset.VAL_SPEAKERS):
        raise ValueError(
            "AudioMNIST validation files do not contain the configured speakers: "
            f"found {sorted(speaker_counts)}, expected {sorted(dataset.VAL_SPEAKERS)}."
        )
    if any(count != 250 for count in counts.values()):
        raise ValueError(
            "Expected 250 validation clips per digit from the five configured "
            f"speakers; found {counts}."
        )
    return samples, {
        "name": "AudioMNIST validation",
        "sample_count": len(samples),
        "speaker_ids": sorted(speaker_counts),
        "class_counts": counts,
        "preprocessing": "Current AudioMNIST one-second fit and bounded RMS normalization.",
    }


def load_personal_recordings():
    """Load the small personal set as an evaluation-only supplement."""
    samples = []
    class_counts = {digit: 0 for digit in DIGITS}
    for digit in DIGITS:
        digit_dir = PERSONAL_RECORDINGS_DIR / str(digit)
        files = sorted(digit_dir.glob("*.m4a"))
        for path in files:
            waveform = load_audio(str(path), normalize=True)
            windows = prepare_raw_audio_windows(waveform)
            samples.append(
                EvaluationSample(
                    sample_id=path.resolve().relative_to(REPOSITORY_ROOT).as_posix(),
                    label=digit,
                    windows=torch.from_numpy(np.stack(windows)),
                    source="Personal recordings",
                )
            )
            class_counts[digit] += 1

    if any(count != 3 for count in class_counts.values()):
        raise ValueError(
            "Expected three personal recordings per digit; "
            f"found {class_counts}."
        )
    return samples, {
        "sample_count": len(samples),
        "class_counts": class_counts,
        "preprocessing": (
            "Decoded and bounded-RMS-normalized at 16 kHz, split into overlapping "
            "one-second windows at 250 ms stride; window probabilities are averaged "
            "into one prediction per recording."
        ),
    }


def _make_model(spec, device):
    checkpoint = REPOSITORY_ROOT / spec.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {spec.name}: {checkpoint}")
    state = _checkpoint_state(checkpoint)
    if spec.name == "v5.0":
        model = SpokenDigitCNN(num_classes=12)
        model.load_state_dict(state, strict=True)
        frontend = AudioToThreeChannelMel(augment=False).eval()
        output_count = 12
    else:
        model = load_legacy_model(state)
        frontend = LegacyAudioFeatures(spec).eval()
        output_count = 10
    return model.to(device).eval(), frontend.to(device).eval(), output_count, checkpoint.stat().st_size


def _predict_probabilities(model, frontend, spec, windows, device, batch_size):
    probabilities = []
    for start in range(0, windows.shape[0], batch_size):
        waveforms = windows[start : start + batch_size].to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            if spec.name == "v5.0":
                pcm = quantize_audio_to_int16(waveforms)
                features = frontend(pcm)
            else:
                features = frontend(waveforms)
            logits = model(features)
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(probabilities, dim=0)


def score_dataset(model, frontend, spec, samples, device, batch_size):
    windows = torch.cat([sample.windows for sample in samples], dim=0)
    window_probabilities = _predict_probabilities(
        model, frontend, spec, windows, device, batch_size
    )

    truths = []
    predictions = []
    confidences = []
    prediction_rows = []
    offset = 0
    for sample in samples:
        window_count = sample.windows.shape[0]
        clip_probabilities = window_probabilities[offset : offset + window_count]
        mean_probabilities = clip_probabilities.mean(dim=0)
        prediction = int(mean_probabilities.argmax().item())
        confidence = float(mean_probabilities[prediction].item())
        truths.append(sample.label)
        predictions.append(prediction)
        confidences.append(confidence)
        prediction_rows.append(
            {
                "sample_id": sample.sample_id,
                "source": sample.source,
                "true_digit": sample.label,
                "predicted_class": prediction,
                "confidence": confidence,
                "window_count": window_count,
                "correct": prediction == sample.label,
            }
        )
        offset += window_count

    precision, recall, f1, support = precision_recall_fscore_support(
        truths, predictions, labels=DIGITS, zero_division=0
    )
    per_digit = [
        {
            "digit": digit,
            "precision": float(precision[digit]),
            "recall": float(recall[digit]),
            "f1": float(f1[digit]),
            "support": int(support[digit]),
        }
        for digit in DIGITS
    ]
    matrix = confusion_matrix(truths, predictions, labels=OUTPUT_CLASSES)
    correct_count = sum(prediction == truth for truth, prediction in zip(truths, predictions))
    return {
        "version": spec.name,
        "dataset": "AudioMNIST + Personal Recordings",
        "sample_count": len(samples),
        "window_count": int(windows.shape[0]),
        "correct_count": correct_count,
        "accuracy": correct_count / len(samples),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_digit": per_digit,
        "confusion_matrix": matrix.tolist(),
        "predictions": prediction_rows,
        "mean_confidence": float(np.mean(confidences)),
    }


def write_results(output_dir, dataset_metadata, results):
    output_dir.mkdir(parents=True, exist_ok=True)
    report_results = []
    for result in results:
        report_results.append(
            {key: value for key, value in result.items() if key != "predictions"}
        )
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "inference-only; model-specific preprocessing; pooled recording-level "
                    "top-1 argmax with no confidence threshold"
                ),
                "datasets": dataset_metadata,
                "results": report_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        fields = (
            "version",
            "dataset",
            "sample_count",
            "correct_count",
            "window_count",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})

    with (output_dir / "per_digit_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fields = ("version", "dataset", "digit", "precision", "recall", "f1", "support")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for metrics in result["per_digit"]:
                writer.writerow(
                    {"version": result["version"], "dataset": result["dataset"], **metrics}
                )

    with (output_dir / "confusion_matrices.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fields = ("version", "dataset", "true_class", "predicted_class", "count")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for true_class, row in enumerate(result["confusion_matrix"]):
                for predicted_class, count in enumerate(row):
                    writer.writerow(
                        {
                            "version": result["version"],
                            "dataset": result["dataset"],
                            "true_class": true_class,
                            "predicted_class": predicted_class,
                            "count": count,
                        }
                    )

    with (output_dir / "recording_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fields = (
            "version",
            "dataset",
            "sample_id",
            "source",
            "true_digit",
            "predicted_class",
            "confidence",
            "window_count",
            "correct",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for row in result["predictions"]:
                writer.writerow(
                    {"version": result["version"], "dataset": result["dataset"], **row}
                )


def plot_accuracy(results, output_path):
    versions = [spec.name for spec in VERSION_SPECS]
    values = [
        next(result["accuracy"] * 100 for result in results if result["version"] == version)
        for version in versions
    ]
    primary = "#c20009"
    secondary = "#f92b35"
    gradient = LinearSegmentedColormap.from_list(
        "digitsense_red_gradient", (secondary, primary)
    )
    background = "#111318"
    foreground = "#f4f4f5"

    figure, axis = plt.subplots(figsize=(13, 7), facecolor=background)
    axis.set_facecolor(background)
    positions = np.arange(len(versions))
    colors = gradient(np.linspace(0.0, 1.0, len(versions)))
    bars = axis.bar(
        positions,
        values,
        width=0.58,
        color=colors,
        edgecolor="none",
        zorder=3,
    )

    axis.bar_label(bars, fmt="%.2f%%", padding=4, color=foreground, fontsize=9)
    axis.set_title(
        "AudioMNIST + Personal Recordings | DigitSense v1.0–v5.0",
        color=foreground,
        pad=18,
    )
    axis.set_ylabel("Combined recording-level accuracy (%)", color=foreground)
    axis.set_xticks(positions, versions)
    axis.set_xlim(-0.6, len(versions) - 0.4)
    axis.set_ylim(0, 110)
    axis.tick_params(colors=foreground)
    axis.grid(axis="y", color="#3a3d45", alpha=0.65, zorder=0)
    for spine in axis.spines.values():
        spine.set_color("#555963")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, facecolor=background)
    plt.close(figure)


def write_report(output_dir, dataset_metadata, results):
    combined_metadata = dataset_metadata["AudioMNIST + Personal Recordings"]
    total_samples = combined_metadata["sample_count"]
    source_counts = combined_metadata["source_counts"]
    personal_weight = source_counts["Personal recordings"] / total_samples * 100
    lines = [
        "# DigitSense v1.0–v5.0 benchmark",
        "",
        "This is an inference-only evaluation. No model was trained or tuned on these results.",
        "",
        "## Accuracy",
        "",
        f"| Model | Combined accuracy | Correct / {total_samples:,} | Macro-F1 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for spec in VERSION_SPECS:
        result = next(result for result in results if result["version"] == spec.name)
        lines.append(
            f"| {spec.name} | {result['accuracy'] * 100:.2f}% "
            f"| {result['correct_count']} / {result['sample_count']} "
            f"| {result['macro_f1']:.4f} |"
        )

    lines.extend(["", "## Dataset and protocol notes", ""])
    lines.extend(
        [
            f"- The one-number comparison pools {source_counts['AudioMNIST validation']:,} "
            f"AudioMNIST validation clips and {source_counts['Personal recordings']} personal "
            f"recordings: {total_samples:,} recordings total. Each recording gets one vote; "
            f"personal recordings contribute {personal_weight:.2f}% of the combined score.",
            "- AudioMNIST uses the existing fixed one-second clip preparation. Personal "
            "recordings are RMS-normalized and split into overlapping one-second windows; "
            "mean window probabilities produce one prediction per recording.",
            "- Scores use each version's feature frontend and plain top-1 argmax. No web "
            "confidence threshold or web VAD is applied. v5.0 Silence/Unknown outputs count "
            "as wrong answers for this digit-only task.",
            "- This is a validation-plus-personal supplement, not an independent test set. "
            "The 30 personal clips are from one speaker and a quiet office.",
            "- The AudioMNIST scores for v1.0–v2.2 are cross-corpus evaluations; those "
            "checkpoints were trained on FSDD.",
            "- The v3.0–v3.2 training speakers included AudioMNIST speakers 12 and 26, "
            "which also occur in this validation split. Treat those results as contaminated.",
            "- v4.0 and v5.0 used validation data for checkpoint/model selection. These "
            "validation scores are not an independent final test.",
            "- The historical v4.0 result of 99.72% remains its separate 2,500-clip test-set "
            "result, evaluated with the v4 feature pipeline and argmax. It is not replaced by "
            "this combined validation-plus-personal metric.",
            "- Each checkpoint is loaded strictly. Legacy checkpoints use their recorded "
            "input channel count and BatchNorm/InstanceNorm state; preprocessing settings "
            "follow the corresponding historical training pipeline.",
            "",
            "See `benchmark_results.json`, `summary.csv`, `per_digit_metrics.csv`, "
            "`confusion_matrices.csv`, and `recording_predictions.csv` for full metrics.",
            "",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: automatically use CUDA when available).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV/JSON results, the report, and the chart.",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    audiomnist_samples, audiomnist_metadata = load_audiomnist_validation()
    personal_samples, personal_metadata = load_personal_recordings()
    samples = audiomnist_samples + personal_samples
    class_counts = {
        digit: sum(sample.label == digit for sample in samples)
        for digit in DIGITS
    }
    metadata = {
        "AudioMNIST + Personal Recordings": {
            "sample_count": len(samples),
            "class_counts": class_counts,
            "source_counts": {
                "AudioMNIST validation": audiomnist_metadata["sample_count"],
                "Personal recordings": personal_metadata["sample_count"],
            },
            "personal_recording_preprocessing": personal_metadata["preprocessing"],
        }
    }
    results = []
    for spec in VERSION_SPECS:
        model, frontend, output_count, checkpoint_size = _make_model(spec, device)
        result = score_dataset(
            model,
            frontend,
            spec,
            samples,
            device,
            batch_size=128 if device.type == "cuda" else 64,
        )
        result["output_class_count"] = output_count
        result["checkpoint_bytes"] = checkpoint_size
        results.append(result)
        print(
            f"{spec.name:5s} | {result['accuracy'] * 100:6.2f}% "
            f"({result['correct_count']}/{result['sample_count']}) | "
            f"macro-F1 {result['macro_f1']:.4f}"
        )
        del model, frontend

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_results(args.output_dir, metadata, results)
    plot_accuracy(results, args.output_dir / "accuracy_comparison.png")
    write_report(args.output_dir, metadata, results)
    print(f"\nBenchmark artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
