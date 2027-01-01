# Real-world clean-voice digit recordings

This dataset contains 30 author-recorded `.m4a` clips: three isolated examples for each English
digit from zero through nine. The recordings were made in a quiet office, representing a typical
close-microphone use case rather than a noisy-room stress test.

The directory name is the ground-truth digit. Filenames are anonymized and do not identify the
speaker. The source recordings were copied from the local `data/Hades/` folder; that downloaded
and working-data directory remains ignored and is not included in Git.

These clips are a small, single-speaker evaluation set. They must never be used to train or tune
the models. Report results on this set separately from the corpus validation split; three clips
per digit are not enough to claim general performance across speakers.

The recordings are provided in this repository for DigitSense benchmark evaluation. No broader
redistribution licence is asserted for the audio.
