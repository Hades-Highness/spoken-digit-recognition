# Model Card — DigitSense v5.0 Preview

| Field | Value |
| :--- | :--- |
| Version | **v5.0 Preview — experimental, unreleased** |
| Status | Archived experiment; its checkpoint and ONNX exports have been removed |
| Task | English spoken digit classification with learned Silence and Unknown rejection classes |
| Outputs | `0`–`9`, `_silence_` (index 10), `_unknown_` (index 11) |
| Primary digit dataset | AudioMNIST — 60 speakers, 30,000 clips |
| Input | Mono raw audio, 16 kHz, one second |
| Architecture | `PreviewSpokenDigitCNN`; original CNN with three in-model audio feature channels |
| Checkpoint | Removed; historical model weights are no longer distributed |
| Browser ONNX | Removed; use the current v5.0 model card for supported exports |
| Training source | Historical v5.0 preview implementation; current `train.py` trains the residual candidate |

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

The tracked preview history is a historical validation run on clean, dataset-derived clips. The
preview checkpoint and ONNX exports have been removed; this card and its history artifacts remain
only to document the experiment.
In particular:

- A digit-free LibriSpeech transcript does not prove that the recording contains no spoken digit.
- CHiME-3 background audio represents a limited set of environments and is not equivalent to
  digital silence or all real microphone noise.
- Class balance and speaker/session separation do not establish calibration or a useful rejection
  threshold; those require held-out testing and real-world recordings.
- `train.py` prints the test score but does not persist it in the history JSON. The tracked
  `models_data/model_v5/history_v5.0-preview.json` is historical preview metadata, not a paired test
  report for the preserved checkpoint.
- Analyze Mode scans the full recording with overlapping one-second windows; Listen Mode waits for
  matching predictions across overlapping windows. Neither removes the need for real-microphone
  evaluation or domain-matched training examples.
- The browser applies bounded RMS normalization to match the training pipeline, but microphone
  resampling and the streaming windows still differ from the curated training clips.

AudioMNIST is MIT-licensed; LibriSpeech and the selected CHiME-3 background dataset are distributed
under CC BY 4.0. Follow each dataset's attribution and terms when redistributing data or derived
models. The project code licence does not replace dataset licences.
