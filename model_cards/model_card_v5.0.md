# Model Card — DigitSense v5.0

| Field | Value |
| :--- | :--- |
| Version | **v5.0 — current official model** |
| GitHub release | Not yet tagged; release assets are still to be published |
| Status | Trained and tested; replaces v4.0 as the current DigitSense model |
| Task | English spoken digit classification with learned Silence and Unknown classes |
| Outputs | `0`–`9`, `_silence_` (index 10), `_unknown_` (index 11) |
| Data | AudioMNIST digits, LibriSpeech digit-free-transcript Unknown candidates, CHiME-3 background Silence candidates |
| Split | AudioMNIST speaker-disjoint; LibriSpeech speaker-disjoint; CHiME-3 session-disjoint |
| Input | Mono raw audio, 16 kHz, one-second windows |
| Frontend | CommandSense-compatible log-mel + Δ + Δ², `n_fft=1024`, `hop_length=256`, 64 mel bins |
| Architecture | CommandSense-derived residual CNN adapted for DigitSense's 12 outputs |
| Checkpoint | `models/digitsense_v5.0.pth` (generated training artifact; not tracked in the source commit) |
| Browser ONNX | `web/public/models/DigitSense_v5.0-shared-frontend.onnx` |
| Test accuracy | **99.77 % reported** on the 12-class test split (3,000 examples; 250 per class) |
| Best validation accuracy | **100.00 % reported** during training |
| Combined benchmark | **99.64 %** (2,521/2,530); AudioMNIST validation + 30 personal recordings |
| Training run | 30 epochs; seed 42; see the v5.0 recipe in the repository README |

## Intended use

Recognize isolated English digit words from one-second audio segments. The model also learns
Silence and Unknown classes to support rejection of non-digit input. It is not intended as
continuous speech recognition.

## Training recipe

Unlike the sequential CNN used by v1.0–v4.0, v5.0 adapts CommandSense's residual CNN backbone to
DigitSense's digit-specialized task and 12 output classes. It consumes the same three-channel
torchaudio Log-Mel, delta, and delta-delta features used by CommandSense. The raw-audio ONNX wrapper
embeds an equivalent frontend and checks numerical feature parity before export.

Training-only augmentations follow the CommandSense recipe:

| Augmentation | Probability | Range |
| :--- | :--- | :--- |
| Circular time shift | 50 % | Up to ±10 % of a one-second clip |
| Spectral pitch shift | 30 % | ±1 semitone |
| Real ambient-noise mix | 50 % overall; half of selected mixes | 5–15 dB SNR |
| Real speech-noise mix | 50 % overall; half of selected mixes | 15–25 dB SNR |
| SpecAugment | Training batches only | Two frequency masks (8 bins), two time masks (10 frames) |

Noise pools come from the training split only. Validation and test are evaluated without
augmentation, and the Silence class is protected from waveform and feature augmentation.

Other training settings are AdamW with learning rate `1e-3`, weight decay `1e-4`, cosine
annealing over 30 epochs, batch size 64, and cross-entropy with label smoothing `0.1`.
The best validation checkpoint is saved.

## Evaluation and evidence

The reported test accuracy is from the user's completed Colab run. The test split contains 250
examples for each of the 10 digits, Silence, and Unknown (3,000 examples total); 99.77 % corresponds
to approximately 2,993 correct predictions. The reported validation accuracy reached 100 % during
the run.

The exact Colab history, per-class classification report, and confusion matrix have not yet been
added to the repository. Treat these metrics as a single-run result, not a multi-seed estimate.
The training/export pipeline has focused tests, but these specific trained weights and ONNX files
must be attached as release assets or otherwise distributed before a fresh clone can use them.

The cross-version benchmark combines 2,500 AudioMNIST validation clips and 30 personal recordings
into one score per model, using each version's preprocessing and top-1 argmax without a rejection
threshold. v5.0 scored 99.64 % (2,521/2,530); v4.0 scored 99.33 % (2,513/2,530). The personal
clips are three examples per digit from one speaker in a quiet office, so they are a small
supplement rather than a broad robustness estimate. The full metrics and per-recording predictions
are in the [v1.0–v5.0 benchmark report](../models_data/benchmark_v1_v5/README.md).

The historical v4.0 result of 99.72 % is from a separate 2,500-clip test split and is not directly
comparable with this validation-plus-personal benchmark.

## Interpretation and caveats

DigitSense v5.0 demonstrates that the shared frontend and training recipe can learn this
12-class dataset, including real speech and ambient-noise augmentation. This is encouraging
evidence for applying the same pipeline to CommandSense with a larger corpus, but it does not
establish that CommandSense will scale without issues or achieve a particular accuracy. CommandSense
has a different 37-class task and requires its own controlled training run and held-out evaluation.

- A digit-free LibriSpeech transcript does not guarantee that the audio contains no spoken digit.
- CHiME-3 is a limited set of environments and does not represent every microphone or acoustic
  condition.
- The test result is from one run and its detailed report is not yet archived here.
- The combined benchmark includes validation data used for checkpoint/model selection and is not
  an independent final test.
- The 30 personal recordings are a small, single-speaker supplement and do not establish broad
  microphone or environment robustness.
- Real-world far-field, continuous speech, and broad device/noise robustness have not been
  comprehensively evaluated.
- A GitHub v5.0 release tag and downloadable model artifacts remain pending.
