# DigitSense — Spoken Digit Recognition

<p align="center">
  <a href="https://github.com/Hades-Highness/spoken-digit-recognition/releases/tag/V4.0.0">
    <img src="https://img.shields.io/github/v/release/Hades-Highness/spoken-digit-recognition?color=7c3aed&label=latest%20release&style=for-the-badge" alt="Latest release">
  </a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#project-status">Project status</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#model-cards">Model cards</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#web-app">Web app</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Project Status

DigitSense v5.0 is the project's current official model. It replaces the earlier CNN backbone with
a residual architecture adapted from CommandSense, then specializes the task for digits plus
learned Silence and Unknown classes. It uses the CommandSense-compatible Log-Mel frontend and
training augmentations. Its reported test accuracy is 99.77 % on the v5.0 12-class test split. The
v4.0 model remains selectable in Gradio as a historical baseline. See the
[v5.0 model card](model_cards/model_card_v5.0.md) for its recipe, evidence, and caveats.

The v4.1 web interface is an independent frontend update, not a model release. The v1.0 through
v4.0 checkpoints remain historical baselines. The v5.0 ONNX exporter provides the raw-audio model
used by the Next.js browser interface. A separate GitHub release/tag for v5.0 has not yet been
published.

---

## Overview

DigitSense is a spoken digit recognition project. The v5.0 `SpokenDigitCNN` adapts CommandSense's
residual backbone to three-channel Log-Mel, delta, and delta-delta features, with 12 outputs:
digits 0–9, Silence, and Unknown. A matching frontend is baked into the raw-audio ONNX graph for
browser inference.

The current model (**v5.0**) has a **reported 99.77 % test accuracy** across its 12-class,
speaker/session-disjoint test split. The previous v4.0 model reached **99.72 % on 2,500 digit-only
clips**. These scores use different class sets and datasets, so they are not a strict
apples-to-apples benchmark.

The main contribution of the repository is the recorded progression rather than the final number.
It documents why a naive split inflates accuracy to 98 %, and which specific changes lifted
generalisation to unseen voices from 48 % to 99.7 %.

**What this repository is:** the v5.0 shared-frontend training/export code, the reproducible v4.0
pipeline (training, evaluation, ONNX/PyTorch inference, web demo), the metrics, curves and
confusion matrices of previous trained versions, and model cards documenting their limitations.

**What it is not:** a production ASR system. See [Reproducibility and limitations](#reproducibility-and-limitations).

---

## Results

### Current model results

| Version | Test accuracy | Test protocol | Evidence |
| :--- | :---: | :--- | :--- |
| **v5.0 (current)** | **99.77 %** (reported) | 12 classes; 250 examples per class (3,000 total) | Colab training run; see [v5.0 model card](model_cards/model_card_v5.0.md) |
| v4.0 | 99.72 % (2,493 / 2,500) | 10 digits; 5 unseen speakers | `models_data/model_v4/report_v4.txt` |

The v5.0 score is the result reported for the trained run; its Colab history, per-class report, and
confusion matrix have not yet been added to the repository. Do not compare the two rows as if they
used the same task or test protocol.

### Version progression

All historical values below are read from the committed artifacts in `models_data/`. The two test columns use
**different protocols and are not comparable to each other**: `Test (1 unseen speaker)` evaluates
on the FSDD speaker `george` (500 clips, 8 kHz), while `Test (5 unseen speakers)` uses the
AudioMNIST multi-speaker holdout (2,500 clips, 16 kHz for v4.0). v5.0 uses a distinct 12-class
test protocol and is documented separately above.

| Version | What changed | Data | Rate | Input | Best val acc | Test (1 unseen speaker) | Model card |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| v1.0 | Baseline CNN | FSDD, naive random 80/20 | 8 kHz | 1-ch | 98.0 % | 98.40 % (in-distribution) | [v1.0](model_cards/model_card_v1.0.md) |
| v2.0 | Speaker-independent split | FSDD, 4 train / 1 val / 1 test speaker | 8 kHz | 1-ch | 59.0 % | 66.00 % | [v2.0](model_cards/model_card_v2.0.md) |
| v2.1 | Noise injection + SpecAugment | FSDD | 8 kHz | 1-ch | 56.8 % | 65.80 % | [v2.1](model_cards/model_card_v2.1.md) |
| v2.2 | `InstanceNorm2d`, stronger regularization | FSDD | 8 kHz | 1-ch | 57.2 % | 64.20 % | [v2.2](model_cards/model_card_v2.2.md) |
| v3.0 | + 4 AudioMNIST speakers, gender balance | 60 % FSDD / 40 % AudioMNIST | 8 kHz | 1-ch | 72.0 % | 61.80 % | [v3.0](model_cards/model_card_v3.0.md) |
| v3.1 | GPU augmentations + label smoothing | 60 % FSDD / 40 % AudioMNIST | 8 kHz | 1-ch | 82.6 % | 77.40 % | [v3.1](model_cards/model_card_v3.1.md) |
| v3.2 | 3-channel features (log-mel + Δ + Δ²) | 60 % FSDD / 40 % AudioMNIST | 8 kHz | 3-ch | 82.4 % | 85.00 % (425/500) | [v3.2](model_cards/model_card_v3.2.md) |
| **v4.0** | 16 kHz, full AudioMNIST, 50/5/5 speaker split | AudioMNIST | 16 kHz | 3-ch | **99.92 %** | **99.72 %** (2,493/2,500) | [v4.0](model_cards/model_card_v4.0.md) |
| **v5.0** | CommandSense frontend + real-noise augmentation; 12 classes | AudioMNIST + LibriSpeech + CHiME-3 | 16 kHz | raw audio / 3-ch frontend | **100.00 % reported** | **99.77 % reported** (3,000 clips) | [v5.0](model_cards/model_card_v5.0.md) |

v5.0 expands the task with learned Silence and Unknown classes and additional speech/background
corpora, so its score is not directly comparable to the digit-only v4.0 score above.

### Historical v1.0–v4.0 holdout benchmark

This archived comparison evaluated v1.0–v4.0 on a fixed five-speaker holdout (~2,500 clips). Its
scores are historical and separate from the current combined validation-plus-personal benchmark:

![Model progression benchmark](models_data/benchmark_comparison.png)

| Version | Setup | Rate | Input | Test accuracy |
| :--- | :--- | :---: | :--- | :---: |
| v1.0 | Baseline (random split) | 8 kHz | 1-ch | 66.5 % |
| v2.0 | Speaker split (FSDD) | 8 kHz | 1-ch | 54.3 % |
| v2.1 | SpecAugment & noise | 8 kHz | 1-ch | 48.0 % |
| v2.2 | `InstanceNorm2d` | 8 kHz | 1-ch | 57.1 % |
| v3.0 | AudioMNIST expansion (60/40) | 8 kHz | 1-ch | 75.9 % |
| v3.1 | GPU augmentations | 8 kHz | 1-ch | 89.5 % |
| v3.2 | 3-channel spectrograms | 8 kHz | 3-ch | 95.4 % |
| v4.0 | High-resolution AudioMNIST | 16 kHz | 3-ch | 99.72 % |

### Combined AudioMNIST + personal recordings benchmark

The chart uses one accuracy per version, pooled over the 2,500-clip AudioMNIST validation split
and 30 personal recordings (2,530 clips total). Each clip contributes one result; the personal
recordings are a small 1.2 % supplement, not a separately weighted score.

![DigitSense v1.0–v5.0 benchmark](models_data/benchmark_v1_v5/accuracy_comparison.png)

It uses each checkpoint's own feature frontend and plain top-1 argmax, with no web confidence
threshold. The personal set is kept outside training while it contributes to this evaluation.

The historical v4.0 result of **99.72 %** remains intact: it is from a separate 2,500-clip test
split scored with the v4.0 pipeline. It is not replaced by, or directly comparable to, the new
validation-plus-personal score. The earlier 70.36 % was a different validation run with the web
0.60 rejection threshold: it rejected 731 of 2,500 clips as Unknown, while accepted predictions
were 99.43 % accurate. That thresholded validation score is not the historical test score or the
top-1 metric used for this comparison.

The [full benchmark report](models_data/benchmark_v1_v5/README.md) includes the single combined
score for every version, per-digit metrics, confusion matrices, and per-recording predictions.

### What the historical holdout benchmark shows

- **A random split hides speaker overfitting.** v1.0 reaches 98.4 % in-distribution and 66.5 % on
  unseen speakers: the model was partly recognising voices rather than digits.
- **Augmentation cannot replace speaker diversity.** On four male FSDD speakers, noise, SpecAugment
  and `InstanceNorm2d` plateau at 54–57 %, and the benchmark *drops* to 48.0 % in v2.1.
- **Adding speakers is the single largest gain** — +18.8 points from v2.2 to v3.0 (57.1 % → 75.9 %).
- **Representation and resolution add the rest** — +23.8 points from v3.0 to v4.0, with Δ/Δ²
  channels and a 16 kHz input both contributing.
- **A one-speaker test set is a noisy estimator.** v3.0 scores worse than v2.2 on `george`
  (61.8 % vs 64.2 %) while scoring far better on the five-speaker benchmark (75.9 % vs 57.1 %).

---

## Model cards

Each version has a model card documenting its configuration, evaluation artifacts when available,
and the caveats that apply to its numbers.

| Version | Card | Focus |
| :--- | :--- | :--- |
| v1.0 | [model_card_v1.0.md](model_cards/model_card_v1.0.md) | Baseline and the speaker-identity leak |
| v2.0 | [model_card_v2.0.md](model_cards/model_card_v2.0.md) | Honest speaker-independent baseline, 66.0 % |
| v2.1 | [model_card_v2.1.md](model_cards/model_card_v2.1.md) | Negative result: augmentation without diversity |
| v2.2 | [model_card_v2.2.md](model_cards/model_card_v2.2.md) | Architectural invariance fixes the loss, not accuracy |
| v3.0 | [model_card_v3.0.md](model_cards/model_card_v3.0.md) | Speaker diversity: the largest single gain |
| v3.1 | [model_card_v3.1.md](model_cards/model_card_v3.1.md) | Augmentation that works once the data supports it |
| v3.2 | [model_card_v3.2.md](model_cards/model_card_v3.2.md) | Dynamic features and temporal resolution |
| v4.0 | [model_card_v4.0.md](model_cards/model_card_v4.0.md) | Historical model release: 16 kHz, 50/5/5 speaker split |
| v4.1 | [model_card_v4.1.md](model_cards/model_card_v4.1.md) | Historical browser interface milestone; model compatibility delivered in v5.0 |
| **v5.0** | [model_card_v5.0.md](model_cards/model_card_v5.0.md) | **Current official model**: 12 classes, CommandSense-compatible frontend |
| v5.0 Preview | [model_card_v5.0-preview.md](model_cards/model_card_v5.0-preview.md) | Archived experiment; checkpoint and exports removed |

Cards with completed training link back to the four artifacts in `models_data/model_v<version>/`: `report_v*.txt`
(per-class precision / recall / F1), `history_v*.json` (per-epoch accuracy and loss), `curve_v*.png`
and `cm_v*.png`.

---

## Pipeline

```mermaid
flowchart LR
    A["Audio clip<br/>(microphone or file)"] --> B["Decode, mono, 16 kHz<br/>librosa, PyAV fallback"]
    B --> C["Denoise<br/>noisereduce"]
    C --> D["VAD segmentation<br/>silero-vad"]
    D --> E["Log-mel, 64 bins<br/>n_fft 1024, hop 256"]
    E --> F["+ Δ, Δ², per-instance<br/>standardization"]
    F --> G["SpokenDigitCNN"]
    G --> H["Digit + confidence<br/>reject below 0.60"]
```

### Audio and feature specification (v4.0)

| Parameter | Value |
| :--- | :--- |
| Sampling rate | 16,000 Hz, mono |
| Duration | 1.0 s (16,000 samples; zero-padded or truncated) |
| `n_mels` | 64 |
| `n_fft` | 1024 (64 ms window) |
| `hop_length` | 256 (16 ms step) |
| Time frames | 63 |
| Channels | 3 — log-mel, Δ (first derivative), Δ² (second derivative) |
| Normalization | Per-instance standardization, $X_{norm} = (X - \mu) / (\sigma + \epsilon)$, $\epsilon = 10^{-6}$ |
| Input tensor | `[batch, 3, 64, 63]` |

The training transform lives in `train.py::process_batch_gpu` and the inference transform in
`preprocessing.py::extract_features`. Both must stay in sync; the constants are duplicated on
purpose so the inference path does not depend on training code.

### Model architecture

| Stage | Configuration | Output shape |
| :--- | :--- | :--- |
| Input | — | `[B, 3, 64, 63]` |
| Conv block 1 | `Conv2d(3→16, 3×3)`, `InstanceNorm2d(16)`, ReLU, `MaxPool2d(2)` | `[B, 16, 32, 31]` |
| Conv block 2 | `Conv2d(16→32, 3×3)`, `InstanceNorm2d(32)`, ReLU, `MaxPool2d(2)` | `[B, 32, 16, 15]` |
| Conv block 3 | `Conv2d(32→64, 3×3)`, `InstanceNorm2d(64)`, ReLU, `MaxPool2d(2)` | `[B, 64, 8, 7]` |
| Pooling | `AdaptiveAvgPool2d((4, 4))` — accepts any input resolution | `[B, 64, 4, 4]` |
| Head | Flatten → `Dropout(0.4)` → `Linear(1024→128)` → ReLU → `Dropout(0.4)` → `Linear(128→10)` | `[B, 10]` |

`InstanceNorm2d` (rather than `BatchNorm2d`) and per-instance standardization both remove
channel-wise speaker style (gain, offset, timbre). That decision dates from v2.2 and survives into
v4.0. Parameter count ≈156 K, i.e. a ≈0.63 MB checkpoint.

---

## Repository layout

```text
.
├── app.py                    # Gradio web interface (single- and multi-digit modes)
├── preprocessing.py          # Inference feature pipeline: decode, denoise, VAD, features
├── inference.py              # Model loading (ONNX → PyTorch fallback) and prediction
├── model.py                  # SpokenDigitCNN architecture + shape smoke test
├── dataset.py                # AudioMNIST dataset, 50/5/5 speaker-independent split
├── train.py                  # GPU-resident feature pipeline, augmentations, training loop
├── evaluate.py               # Confusion matrix + classification report for one checkpoint
├── requirements.txt          # Runtime dependencies (unpinned)
├── LICENSE                   # MIT
├── models/                   # Shipped checkpoints: digitsense_v1.0.pth … digitsense_v4.0.pth
├── model_cards/              # One model card per version, with metrics and figures
│   └── model_card_v1.0.md … model_card_v4.0.md
├── models_data/              # Per-version metrics: cm_*.png, curve_*.png, history_*.json, report_*.txt
│   ├── benchmark_comparison.png
│   └── model_v1/ … model_v4/
└── data/                     # Datasets (git-ignored — see Datasets)
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Hades-Highness/spoken-digit-recognition.git
cd spoken-digit-recognition
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The v4.0 checkpoint (`models/digitsense_v4.0.pth`) is committed, so the demo runs without training.
`torch` and `torchaudio` install a CPU build by default; for GPU training, install the CUDA build
matching your driver from the PyTorch index first.

The v5.0 downloader uses `aria2c` for HTTP archives and files when it is installed, and falls back
to Python's `urllib` otherwise. Install `aria2c` in Colab or your local environment for parallel
downloads; AudioMNIST itself is cloned with Git and normalized into `data/AudioMNIST/<speaker>/`.

### 2. Run the web app

```bash
python app.py
```

Open the printed local URL, record a digit with the microphone (or upload a clip), press
**Recognize**. See [Web app](#web-app) for what the interface does.

### 3. Check the architecture loads

```bash
python model.py     # prints "Architecture check passed." and the output shape
```

### 4. (Optional) ONNX backend

Drop `digitsense_v4.0.onnx` (from the [V4.0.0 release](https://github.com/Hades-Highness/spoken-digit-recognition/releases/tag/V4.0.0))
into `onnx/`. `inference.py` prefers ONNX Runtime when the file exists and the graph's input shape
matches the 63-frame feature tensor, and falls back to the PyTorch checkpoint otherwise.

---

## Training

### 1. Get the data

The loader uses **AudioMNIST** at `data/<speaker_id>/*.wav` with file names of the form
`<digit>_<speaker_id>_<index>.wav`. If no WAV files are found, it shallow-clones the official
GitHub repository and checks out only its `data/` directory. Install Git before training if the
dataset is not already present. The current AudioMNIST loader does not use `aria2c`; that tool is
useful for the additional HTTP archive datasets planned for the 12-class training pipeline.

```text
data/
├── 01/
│   └── 0_01_0.wav …
├── 02/
└── …
```

All clips are decoded, converted to mono, resampled to 16 kHz, padded or truncated to one second,
RMS-normalized, and cached in memory. The speaker split uses `TEST_SPEAKERS` / `VAL_SPEAKERS`
(5 + 5 of the 60 speakers; the remaining 50 speakers are training speakers). Real ambient-noise
clips from the CHiME-3 Silence class and speech clips from the LibriSpeech Unknown class are sampled
only from the training split for augmentation. Validation and test recordings are never augmentation
sources.

```bash
python dataset.py     # prints the train / val / test sample counts
```

### 2. Train

```bash
python train.py
```

| Setting | Value (in `train.py`) |
| :--- | :--- |
| Epochs | 30 |
| Optimizer | AdamW, lr `1e-3`, weight decay `1e-4` |
| Schedule | `CosineAnnealingLR(T_max=epochs)` |
| Loss | `CrossEntropyLoss(label_smoothing=0.1)` |
| Batch size | 64 |
| Seed | 42 (Python, NumPy, PyTorch, CUDA) |
| Architecture | CommandSense-style residual CNN over three Log-Mel feature channels |
| Feature extraction | CommandSense-compatible torchaudio Log-Mel + delta + delta-delta |
| Checkpoint selection | Best validation accuracy → `models/digitsense_v5.0.pth` |
| Outputs | `models/digitsense_v5.0.pth`, `curve_v5.0.png`, `history_v5.0.json` |

The earlier raw-audio v5 preview checkpoint and ONNX exports used a different frontend and are not
compatible with this pipeline. Those preview model files have been removed; the current checkpoint
and exports use the aligned v5.0 frontend.

The history JSON also records the configuration that produced it, under a `config` key. On CUDA,
training uses mixed precision and cuDNN benchmarking. The cosine schedule reaches its minimum
learning rate at the end of the 30th epoch.

### 3. Augmentations (training only, applied on GPU)

| Augmentation | Probability | Range |
| :--- | :--- | :--- |
| Time shift | 50 % | Up to ±10 % of the one-second clip |
| Spectral pitch shift | 30 % | ±1 semitone |
| Real ambient noise | 50 % overall, half of selected noise clips | 5–15 dB SNR |
| Real speech noise | 50 % overall, half of selected noise clips | 15–25 dB SNR |
| SpecAugment | Every training batch | Two frequency masks (8 bins) and two time masks (10 frames) |

All augmentations are disabled during validation, test, export, and inference. The Silence class is
excluded from waveform and feature masking. Python inference uses the same frontend; the exported
raw-audio ONNX graph includes it and checks feature parity before export.

---

## Evaluation

```bash
python evaluate.py                                   # v4.0 on the test split
python evaluate.py --version v3.2 --out-dir models_data/model_v3.2
python evaluate.py --version v4.0 --split val
```

`evaluate.py` loads `models/digitsense_<version>.pth` and writes `cm_<version>.png` (10×10
confusion matrix, 300 dpi) and `report_<version>.txt` (per-class precision / recall / F1 and overall
accuracy) into `--out-dir`.

> `evaluate.py` reproduces the **v4.0** feature recipe (16 kHz, 3-channel) with the retained
> `LegacySpokenDigitCNN`. The v5.0 `SpokenDigitCNN` accepts three-channel frontend features.
> Checkpoints v1.0–v3.1 were
> trained on 1-channel log-mel, so re-evaluating them requires restoring their model definition and
> their 8 kHz feature pipeline first.

---

## Web app

`app.py` starts a Gradio interface with two modes:

| Mode | Behaviour |
| :--- | :--- |
| **Single Digit** | VAD-trims the clip to the first speech span and predicts one digit |
| **Multi-Digit** | Splits the recording into one segment per detected burst and predicts a digit per segment |

Both modes show the waveform (with VAD spans highlighted) and the log-mel spectrogram of the
processed input for v4.0, plus per-digit or per-segment probabilities. The model selector defaults
to v4.0 and also offers the v5.0 PyTorch checkpoint, FP32 ONNX export, and INT8 ONNX export. The
selected backend and device are shown in the status field and prediction details.

v4.0 keeps its VAD, feature extraction, and optional denoising behavior. The v5.0 raw-audio export
uses the same bounded RMS normalization as training and does not apply the denoiser. In Single
Digit mode it uses the first VAD speech span, or feeds silence to the learned rejection classes if
no speech is detected. In Multi-Digit mode it classifies each VAD span separately. Its waveform
plot is available, while the separate log-mel plot is only available for v4.0.

The v5.0 Gradio path keeps 100 ms of audio context on both sides of each VAD span before creating
model windows. The Next.js browser interface does not run VAD: live inference uses overlapping
one-second windows, while recording analysis evaluates windows across the whole recording.

Inference details worth knowing:

- For v4.0, input audio is RMS-normalized before denoising and VAD. For v5.0, each one-second raw
  audio window is normalized separately to match the training pipeline.
- Browser recordings arrive as WebM/Opus, which libsndfile cannot read; `preprocessing.py` decodes
  them with PyAV as a fallback, so no system FFmpeg is required.
- v4.0 rejects silent clips before inference; v5.0 can classify them with its Silence/Unknown
  outputs. Unreadable clips are rejected for either model version.
- If a selected model file is missing or incompatible, Gradio shows its status and an error result
  instead of silently switching to another v5 backend.

The separate [`web/`](web/README.md) Next.js client is the v4.1 web interface. It targets ONNX
Runtime Web with raw 16 kHz audio and WASM inference. Export the v5.0 model using the instructions
below to provide its raw-audio ONNX model.

---

## ONNX inference

`inference.py` resolves the backend in this order:

1. `onnx/digitsense_v4.0.onnx` via ONNX Runtime (CPU provider), **if** the exported graph's static
   input shape matches the real 63-frame feature tensor.
2. `models/digitsense_v4.0.pth` via PyTorch (CUDA if available, else CPU).
3. Otherwise the engine reports itself unavailable and the app explains why.

This exists because the model is small enough that CPU-only ONNX inference is convenient for demos,
while training remains PyTorch. The shape check prevents a stale export from silently producing
wrong predictions.

The v5.0 classifier trains on CommandSense-compatible Log-Mel, delta, and delta-delta features.
The exporter embeds that same frontend in the raw-audio ONNX graph. Train the new checkpoint and
export the full-precision and dynamically quantized INT8 graphs with:

```bash
python train.py
python export_web_onnx.py
```

The exporter first checks parity between the training and ONNX frontends, then writes the new
residual model to `onnx/digitsense_v5.0.onnx` and `onnx/digitsense_v5.0.int8.onnx` at opset 17, and copies the full-precision graph to
`web/public/models/DigitSense_v5.0-shared-frontend.onnx` for the Next.js client. Both graphs accept mono,
normalized 16 kHz audio as `float32`; the batch dimension is dynamic. Gradio can select either
export explicitly or use the v5.0 PyTorch checkpoint. Re-export after retraining: the obsolete
preview exports were removed and must not be used with the current model.

---

## Datasets

| Dataset | Purpose | Download / normalized layout | Licence |
| :--- | :--- | :--- | :--- |
| [AudioMNIST](https://github.com/soerenab/AudioMNIST) | Primary digit source (30,000 clips) | Git clone; normalized to `data/AudioMNIST/<speaker_id>/<digit>_<speaker>_<index>.wav` | MIT |
| [LibriSpeech dev-clean](https://www.openslr.org/12) | Candidate Unknown speech; full utterances whose transcript has no digit token | `aria2c`/`urllib`; extracted under `data/LibriSpeech/dev-clean/` | CC BY 4.0 |
| [CHiME-3 background noise](https://huggingface.co/datasets/chimechallenge/chime3-background-noise) | Candidate Silence/no-speech examples; CH1 background recordings only | `aria2c`/`urllib`; normalized to `data/CHiME3/backgrounds/` | CC BY 4.0 |
| [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) | Historical v1.0–v3.2 digit source | `{digit}_{speakerName}_{index}.wav` | CC BY-SA 4.0 |
| [Personal recordings](personal_recordings/README.md) | Small supplementary set added to AudioMNIST validation; 3 recordings per digit | `personal_recordings/<digit>/` | Personal recordings included for this benchmark |

- **v4.0** uses AudioMNIST only, with a 50 / 5 / 5 speaker split.
- **v5.0** uses AudioMNIST as the only positive digit source. It adds LibriSpeech
  dev-clean utterances without digit words/numerals for Unknown and CHiME-3 background recordings
  for Silence. Speech is filtered at the utterance level (the transcripts do not provide
  word-level timestamps); real-world performance of the new classes has not been established.
  Speaker/session-separated splits keep recordings from the same source speaker/session together.
- The negative examples are balanced against digit counts per split, rather than treating the
  entire larger corpus as the training set. The downloader does not clone Speech Commands.
- **v1.0 – v3.2** were trained on FSDD and a 60/40 FSDD + AudioMNIST mixture at 8 kHz. Those data
  pipelines are **not** part of this repository any more, so the historical metrics in
  `models_data/` are preserved as records but cannot be regenerated from this code.
- Dataset licences are independent of the code licence: FSDD is share-alike (CC BY-SA 4.0), which
  is more restrictive than this project's MIT licence. Cite both datasets (see
  [Citation](#citation)).

---

## Reproducibility and limitations

**Reproducible today:** the v1.0–v5.0 inference benchmark (when the checkpoints and local datasets
are present), v4.0 evaluation/inference, and the v5.0 shared-frontend training/export pipeline. Run
`python benchmarks/benchmark_models.py` to regenerate the benchmark outputs; it does not train
models or download datasets. The v5.0 score in the model card is reported from the Colab run; its
full history and per-class test report still need to be added to make that result independently
auditable. A GitHub release/tag and downloadable release assets have not yet been published.

**Known gaps and limitations:**

- **The v4.0 checkpoint is historical.** The current `train.py` produces a separate v5.0
  feature-input checkpoint; v4.0 remains selectable in Gradio as the legacy feature-input baseline.
- **CommandSense scaling is a promising hypothesis, not a result of this experiment.** DigitSense
  v5.0 shows that its shared frontend/training recipe can learn this 12-class dataset. It does not
  prove how CommandSense will perform on a much larger corpus or its different 37-class task; that
  needs its own controlled training and held-out evaluation.
- **Historical checkpoints are not loadable by the current architecture.** v1.0–v3.1 used 1-channel
  log-mel, while `model.py` builds `Conv2d(in_channels=3, ...)`. Verify with
  `python -c "import torch; print(torch.load('models/digitsense_v1.0.pth')['conv1.0.weight'].shape)"`.
- **The combined benchmark is a validation metric, not an independent test.** v4.0 and v5.0
  checkpoints were selected using their validation data; the historical v4.0 99.72 % score is
  retained separately from the combined validation-plus-personal score.
- **Metrics are single-run.** Training was unseeded for every version up to v3.2; the patch adding
  a seed to `train.py` does not retroactively make those runs reproducible.
- Clips are force-fitted to 1.0 s, so utterances longer than one second are truncated, and shorter
  clips are zero-padded. The v5.0 pipeline uses real training-split ambient and speech noise, but
  robustness to unseen recording conditions still needs external evaluation.
- Scope: single spoken digits (0–9), one utterance per VAD segment, English digit words, close-mic
  recordings. The confidence threshold (0.60) is a fixed heuristic, not a calibrated probability.

---

## Roadmap

- [x] Align the v5.0 frontend and training augmentations with CommandSense and add the raw-audio
      opset-17 ONNX export path for browser/WASM inference.
- [ ] Re-run v4.0 with the seed in place and record the true configuration and epoch count, then
      update `history_v4.json` and the [v4.0 model card](model_cards/model_card_v4.0.md).
- [x] Add the combined v1.0–v5.0 benchmark script and results for AudioMNIST validation plus
      personal recordings.
- [ ] Add a screenshot or short GIF of the web interface to the README and to
      [Web app](#web-app).
- [ ] Add a smoke-test suite and a CI workflow (lint, `python model.py`, one training batch).
- [ ] Pin dependency versions, or add a `pyproject.toml` / lock file.
- [ ] Record the hardware used and the wall-clock training time per version.
- [ ] Publish a v5.0 GitHub release/tag with the checkpoint, ONNX models, and full test artifacts.
- [ ] Add a BibTeX entry for the project itself so others can cite DigitSense.
- [ ] Restore the historical 8 kHz pipelines in an `archive/` folder if the v1.0–v3.2 checkpoints
      are to remain comparable.

---

## Citation


**AudioMNIST** (used by v4.0):

```bib
@article{audiomnist2023,
    title = {AudioMNIST: Exploring Explainable Artificial Intelligence for audio analysis on a simple benchmark},
    journal = {Journal of the Franklin Institute},
    year = {2023},
    issn = {0016-0032},
    doi = {https://doi.org/10.1016/j.jfranklin.2023.11.038},
    author = {Sören Becker and Johanna Vielhaben and Marcel Ackermann and Klaus-Robert Müller and Sebastian Lapuschkin and Wojciech Samek},
    keywords = {Deep learning, Neural networks, Interpretability, Explainable artificial intelligence, Audio classification, Speech recognition},
}
```

**FSDD** (used by v1.0–v3.2): see the
[Free Spoken Digit Dataset repository](https://github.com/Jakobovski/free-spoken-digit-dataset),
which is versioned on Zenodo — cite the DOI of the version you used.

---

## Licence

This project is released under the [MIT License](LICENSE) — © 2026 Hades-Highness.

The datasets keep their own terms: AudioMNIST is distributed under the MIT License and FSDD under
CC BY-SA 4.0. Model checkpoints in `models/` and release assets are covered by this project's MIT
licence, but any use of the datasets to retrain or redistribute models must respect the dataset
licences as well.

---

## Acknowledgements

- [AudioMNIST](https://github.com/soerenab/AudioMNIST) and
  [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) for the data.
- [silero-vad](https://github.com/snakers4/silero-vad) for voice activity detection.
- [noisereduce](https://github.com/timsainb/noisereduce) for spectral-gate denoising.
- [Gradio](https://github.com/gradio-app/gradio), [PyTorch](https://pytorch.org/),
  [torchaudio](https://pytorch.org/audio/), [librosa](https://librosa.org/) and
  [PyAV](https://github.com/PyAV-Org/PyAV) for the framework stack.
