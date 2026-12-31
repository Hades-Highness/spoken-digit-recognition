# Model Card — DigitSense v5.0 Preview

| Field | Value |
| :--- | :--- |
| Version | **v5.0 Preview — experimental, unreleased** |
| Status | Training pipeline in progress; no trained 12-class checkpoint or evaluation metrics yet |
| Task | English spoken digit classification with learned Silence and Unknown rejection classes |
| Outputs | `0`–`9`, `_silence_` (index 10), `_unknown_` (index 11) |
| Primary digit dataset | AudioMNIST — 60 speakers, 30,000 clips |
| Input | Mono raw audio, 16 kHz, one second |
| Architecture | `SpokenDigitCNN`; Log-Mel, delta, and delta-delta features computed in-model |
| Training entry point | `train.py` |
| Export entry point | `export_web_onnx.py` |

## Intended data recipe

- **Digits:** AudioMNIST remains the only source of positive digit examples. Its fixed speaker
  split uses 50 training speakers, 5 validation speakers, and 5 test speakers.
- **Unknown:** LibriSpeech `dev-clean` utterances whose transcript contains no spelled-out digit
  or numeric digit token. Since the transcripts do not provide word-level timestamps, filtering
  and cropping are performed at the utterance level, not by extracting verified non-digit words.
  LibriSpeech speakers are assigned to disjoint train, validation, and test splits.
- **Silence:** CHiME-3 background-only recordings from channel CH1. Recordings from a session are
  kept in the same split.
- Per-split Unknown and Silence counts are capped at the smallest digit-class count, so neither
  additional corpus overwhelms the primary digit dataset.

The loader downloads AudioMNIST through a sparse Git checkout and normalizes its files to
`data/AudioMNIST/<speaker_id>/`. HTTP archives and files use `aria2c` when available, with a
Python `urllib` fallback. Decoded one-second waveforms are cached as `int16` tensors in system RAM;
batch conversion, augmentations, and model training run on the selected PyTorch device.

## Limitations and evaluation status

This is a data and training design, not evidence that the classes work in real-world use. No
12-class checkpoint has been trained or evaluated yet. In particular:

- A digit-free LibriSpeech transcript does not prove that the recording contains no spoken digit.
- CHiME-3 background audio represents a limited set of environments and is not equivalent to
  digital silence or all real microphone noise.
- Class balance and speaker/session separation do not establish calibration or a useful rejection
  threshold; those require held-out testing and real-world recordings.
- The committed web artifact is still the legacy 10-output model. The v5.0 Preview exports are
  not available until a compatible 12-class checkpoint is trained.

AudioMNIST is MIT-licensed; LibriSpeech and the selected CHiME-3 background dataset are distributed
under CC BY 4.0. Follow each dataset's attribution and terms when redistributing data or derived
models. The project code licence does not replace dataset licences.
