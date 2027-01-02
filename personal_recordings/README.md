# Personal recordings

This supplementary set contains 30 personal `.m4a` microphone recordings: three spoken examples
for each English digit from zero through nine. The repository author, Hades-Highness, recorded
them in a quiet office while testing DigitSense with real microphone audio.

The directory name is the ground-truth digit. Filenames are recording indices within each digit.

The benchmark combines these clips with the 2,500-example AudioMNIST validation split into one
2,530-recording score. These 30 personal examples are a small supplement, not a population-wide
robustness set. Keep them out of training when using the combined score for evaluation.

The benchmark gives every recording one prediction; overlapping windows from one personal
recording are combined before its single prediction is scored.
