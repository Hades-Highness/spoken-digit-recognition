const TARGET_RMS = 0.1;
const MIN_GAIN = 0.1;
const MAX_GAIN = 10;
const CLIP_LIMIT = 0.99;
const RMS_FLOOR = 1e-6;

/** Match the bounded RMS normalization used when preparing training clips. */
export function normalizeWaveformForModel(
  waveform: Float32Array,
): Float32Array {
  if (waveform.length === 0) {
    throw new Error("Cannot normalize an empty audio window.");
  }

  let squaredTotal = 0;
  for (const sample of waveform) {
    squaredTotal += sample * sample;
  }

  const rms = Math.sqrt(squaredTotal / waveform.length);
  const gain = Math.min(
    MAX_GAIN,
    Math.max(MIN_GAIN, TARGET_RMS / Math.max(rms, RMS_FLOOR)),
  );
  const normalized = new Float32Array(waveform.length);
  for (let index = 0; index < waveform.length; index += 1) {
    normalized[index] = Math.min(
      CLIP_LIMIT,
      Math.max(-CLIP_LIMIT, waveform[index] * gain),
    );
  }
  return normalized;
}
