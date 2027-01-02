# DigitSense — Spoken Digit Recognition

<p align="center">
  <img src="https://img.shields.io/badge/current%20model-v5.0-c20009?style=for-the-badge" alt="Current model: DigitSense v5.0">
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
  <a href="#web-app">Web app</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Project Status

DigitSense v5.0 is the current official model: a CommandSense-derived residual CNN with 12 classes
total (10 digits, Silence, and Unknown). The official web application is the Next.js app in
[`web/`](web/), which runs the v5.0 ONNX model in the browser. A GitHub release/tag has not been
published yet; release publication is planned separately. See the
[v5.0 model card](model_cards/model_card_v5.0.md) for model details and evaluation caveats.

---

## Overview

DigitSense v5.0 adapts CommandSense's residual CNN to three-channel Log-Mel, delta, and
delta-delta features, with **12 outputs total: the 10 digits (0–9), Silence, and Unknown**. Its
ONNX model includes the matching audio frontend for browser inference.

The main contribution of this repository is the documented model progression and the current,
reproducible v5.0 training, export, and web inference pipeline.

**What this repository is:** the official v5.0 model, its training/export code, the Next.js web app,
historical model cards, and a cross-version benchmark on a common validation dataset.

**What it is not:** a production ASR system. See [Reproducibility and limitations](#reproducibility-and-limitations).

---

## Results

### v5.0 training evaluation

The completed v5.0 training run reported **99.77 % test accuracy** on a speaker/session-disjoint
test split with **12 classes total** (10 digits, Silence, and Unknown; 3,000 examples). Its Colab
history and per-class test report have not yet been added to the repository; see the
[v5.0 model card](model_cards/model_card_v5.0.md) for details.

### Combined v1.0–v5.0 benchmark

This is the single cross-version benchmark presented in this README: 2,500 AudioMNIST validation
clips plus 30 personal recordings, one top-1 prediction per recording. Each model uses its own
preprocessing; there is no confidence rejection threshold. Because every target is a digit, v5.0
Silence or Unknown predictions count as incorrect.

![Combined AudioMNIST and personal-recording benchmark for DigitSense v1.0–v5.0](models_data/benchmark_v1_v5/accuracy_comparison.png)

The combined accuracy is 99.64 % for v5.0 and 99.33 % for v4.0. The historical v4.0 test result
of 99.72 % came from a separate 2,500-clip test split, so it remains a distinct metric and is not
replaced by this validation benchmark. The [full benchmark report](models_data/benchmark_v1_v5/README.md)
contains the score for every version, per-digit metrics, confusion matrices, and per-recording
predictions.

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
| **v5.0** | [model_card_v5.0.md](model_cards/model_card_v5.0.md) | **Current official model**: 12 total classes (10 digits + Silence + Unknown) |

Cards with completed training link back to the four artifacts in `models_data/model_v<version>/`: `report_v*.txt`
(per-class precision / recall / F1), `history_v*.json` (per-epoch accuracy and loss), `curve_v*.png`
and `cm_v*.png`.

---

## Pipeline

```mermaid
flowchart LR
    A["Microphone or audio file"] --> B["Mono, 16 kHz<br/>one-second audio windows"]
    B --> C["ONNX frontend<br/>Log-Mel + Δ + Δ²"]
    C --> D["CommandSense-derived<br/>residual CNN"]
    D --> E["12 classes total<br/>10 digits + Silence + Unknown"]
```

### v5.0 audio and feature specification

| Parameter | Value |
| :--- | :--- |
| Input | Mono raw audio, 16,000 Hz |
| Window | 1.0 s (16,000 samples) |
| `n_mels` | 64 |
| `n_fft` | 1024 |
| `hop_length` | 256 |
| Feature channels | Log-Mel, delta, delta-delta |
| Architecture | CommandSense-derived residual CNN |
| Classes | 12 total: 10 digits, Silence, Unknown |

The v5.0 ONNX graph accepts raw audio and embeds the matching feature frontend, so the Next.js app
does not need a Python inference server.

---

## Repository layout

```text
.
├── web/                      # Official Next.js browser app
│   ├── public/models/        # v5.0 ONNX models used by the app
│   └── screenshots/          # Web app screenshots used in this README
├── train.py                  # v5.0 training pipeline
├── export_web_onnx.py        # Export the model and frontend for browser inference
├── model.py                  # v5.0 residual CNN
├── dataset.py                # AudioMNIST and supplementary training data
├── models/digitsense_v5.0.pth
├── onnx/                     # v5.0 full-precision and INT8 exports
├── benchmarks/               # Cross-version benchmark script
├── models_data/benchmark_v1_v5/ # Benchmark chart and detailed results
├── model_cards/              # Historical cards and the current v5.0 model card
├── personal_recordings/      # 30 personal clips used in the combined benchmark
└── data/                     # Training datasets (git-ignored; see Datasets)
```

---

## Quickstart

### Run the official web app

```bash
git clone https://github.com/Hades-Highness/spoken-digit-recognition.git
cd spoken-digit-recognition
cd web
npm install
npm run dev
```

Open the local URL printed by Next.js (usually `http://localhost:3000`). The app uses the v5.0
ONNX model included under `web/public/models/` and runs inference in the browser.

### Set up Python for training and benchmark tools

```bash
cd ..
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build separately if you plan to train on an NVIDIA GPU. The
Next.js inference app does not require the Python environment.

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

## Web app

The official web app is the Next.js application in [`web/`](web/). It runs v5.0 inference locally
in the browser with ONNX Runtime Web and WASM; it does not depend on a Python inference server.
**Listen Mode** performs live microphone inference, and **Analyze Mode** processes a recording.
Both use the same v5.0 model assets stored in `web/public/models/`.

To start the app, follow the [Quickstart](#quickstart). The app's package scripts also provide
`npm run build` and `npm start` for a production build and local serving.

### Listen Mode

Listen Mode continuously monitors the selected microphone and shows recognized digits in the
session history.

![Listen Mode: live microphone recognition](web/screenshots/Web-ListenMode.png)

### Analyze Mode

Analyze Mode records a single digit or accepts an uploaded audio clip, then displays its prediction
and confidence.

![Analyze Mode: recording and audio upload](web/screenshots/Web-AnalyzeMode.png)

### Model Info

Model Info summarizes the model's input format, ONNX/WASM runtime, output classes, confidence
threshold, and supported digits.

![Model Info: v5.0 model details](web/screenshots/Web-ModelInfo.png)

### Settings

Settings let users select a microphone, adjust the confidence threshold, and clear the local
detection history.

![Settings: microphone and recognition preferences](web/screenshots/Web-Settings.png)

## ONNX model export

The Next.js app loads
`web/public/models/DigitSense_v5.0-shared-frontend.onnx`. To regenerate the browser exports after
training, run:

```bash
python export_web_onnx.py
```

The exporter checks numerical parity between the training and ONNX frontends, then writes the
full-precision and dynamically quantized INT8 exports under `onnx/` and copies the browser model to
`web/public/models/`. The graph accepts mono 16 kHz audio as `float32`, with a dynamic batch
dimension.

---

## Datasets

| Dataset | Purpose | Download / normalized layout | Licence |
| :--- | :--- | :--- | :--- |
| [AudioMNIST](https://github.com/soerenab/AudioMNIST) | Primary digit source for v5.0 (30,000 clips) and validation benchmark | Git clone; normalized to `data/AudioMNIST/<speaker_id>/<digit>_<speaker>_<index>.wav` | MIT |
| [LibriSpeech dev-clean](https://www.openslr.org/12) | Candidate Unknown speech; full utterances whose transcript has no digit token | `aria2c`/`urllib`; extracted under `data/LibriSpeech/dev-clean/` | CC BY 4.0 |
| [CHiME-3 background noise](https://huggingface.co/datasets/chimechallenge/chime3-background-noise) | Candidate Silence/no-speech examples; CH1 background recordings only | `aria2c`/`urllib`; normalized to `data/CHiME3/backgrounds/` | CC BY 4.0 |
| [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) | Historical v1.0–v3.2 digit source | `{digit}_{speakerName}_{index}.wav` | CC BY-SA 4.0 |
| [Personal recordings](personal_recordings/README.md) | Small supplementary set added to AudioMNIST validation; 3 recordings per digit | `personal_recordings/<digit>/` | Personal recordings included for this benchmark |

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

**Reproducible today:** the Next.js app uses the included v5.0 ONNX model, and the v5.0
training/export pipeline and combined benchmark can be run when their dependencies, checkpoints,
and local datasets are available. Run `python benchmarks/benchmark_models.py` to regenerate the
benchmark outputs; it does not train models or download datasets. The reported v5.0 training-test
score comes from the Colab run; its full history and per-class report still need to be added for
independent auditing. A formal GitHub release/tag has not been published yet; it is planned
separately. The checkpoint and ONNX model files are already tracked in this repository.

**Known gaps and limitations:**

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
- [x] Add the combined v1.0–v5.0 benchmark script and results for AudioMNIST validation plus
      personal recordings.
- [x] Add screenshots of Listen Mode, Analyze Mode, Model Info, and Settings to the
      [Web app](#web-app) section.
- [x] Add focused tests for the dataset, v5.0 frontend/inference, and cross-version benchmark.
- [ ] Add a CI workflow to run lint, tests, and a training smoke test.
- [ ] Pin dependency versions, or add a `pyproject.toml` / lock file.
- [ ] Record the hardware used and the wall-clock training time per version.
- [ ] Publish a v5.0 GitHub release/tag with the checkpoint, ONNX models, and full test artifacts.
- [ ] Add a BibTeX entry for the project itself so others can cite DigitSense.
- [ ] Restore the historical 8 kHz pipelines in an `archive/` folder if the v1.0–v3.2 checkpoints
      are to remain comparable.

---

## Citation


**AudioMNIST** (used by v5.0 and the combined benchmark):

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
- [PyTorch](https://pytorch.org/), [torchaudio](https://pytorch.org/audio/),
  [librosa](https://librosa.org/) and
  [PyAV](https://github.com/PyAV-Org/PyAV) for the framework stack.
