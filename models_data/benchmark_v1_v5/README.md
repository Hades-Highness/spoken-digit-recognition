# DigitSense v1.0–v5.0 benchmark

This is an inference-only evaluation. No model was trained or tuned on these results.

## Accuracy

| Model | Combined accuracy | Correct / 2,530 | Macro-F1 |
| :--- | ---: | ---: | ---: |
| v1.0 | 81.54% | 2063 / 2530 | 0.8143 |
| v2.0 | 56.64% | 1433 / 2530 | 0.5379 |
| v2.1 | 60.95% | 1542 / 2530 | 0.5887 |
| v2.2 | 64.51% | 1632 / 2530 | 0.6412 |
| v3.0 | 90.24% | 2283 / 2530 | 0.9005 |
| v3.1 | 94.90% | 2401 / 2530 | 0.9486 |
| v3.2 | 92.49% | 2340 / 2530 | 0.9229 |
| v4.0 | 99.33% | 2513 / 2530 | 0.9933 |
| v5.0 | 99.64% | 2521 / 2530 | 0.9982 |

## Dataset and protocol notes

- The one-number comparison pools 2,500 AudioMNIST validation clips and 30 personal recordings: 2,530 recordings total. Each recording gets one vote; personal recordings contribute 1.19% of the combined score.
- AudioMNIST uses the existing fixed one-second clip preparation. Personal recordings are RMS-normalized and split into overlapping one-second windows; mean window probabilities produce one prediction per recording.
- Scores use each version's feature frontend and plain top-1 argmax. No web confidence threshold or web VAD is applied. v5.0 Silence/Unknown outputs count as wrong answers for this digit-only task.
- This is a validation-plus-personal supplement, not an independent test set. The 30 personal clips are from one speaker and a quiet office.
- The AudioMNIST scores for v1.0–v2.2 are cross-corpus evaluations; those checkpoints were trained on FSDD.
- The v3.0–v3.2 training speakers included AudioMNIST speakers 12 and 26, which also occur in this validation split. Treat those results as contaminated.
- v4.0 and v5.0 used validation data for checkpoint/model selection. These validation scores are not an independent final test.
- The historical v4.0 result of 99.72% remains its separate 2,500-clip test-set result, evaluated with the v4 feature pipeline and argmax. It is not replaced by this combined validation-plus-personal metric.
- Each checkpoint is loaded strictly. Legacy checkpoints use their recorded input channel count and BatchNorm/InstanceNorm state; preprocessing settings follow the corresponding historical training pipeline.

See `benchmark_results.json`, `summary.csv`, `per_digit_metrics.csv`, `confusion_matrices.csv`, and `recording_predictions.csv` for full metrics.
