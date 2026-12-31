import {
  HOP_SAMPLES,
  SAMPLE_RATE,
  WINDOW_SAMPLES,
  type InferenceResult,
} from "./onnxInference";
import { normalizeWaveformForModel } from "./audioNormalization";

/** Decodes a browser recording and resamples it to the model's mono rate. */
export async function decodeRecording(blob: Blob): Promise<Float32Array> {
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const outputLength = Math.ceil(decoded.duration * SAMPLE_RATE);
    const offlineContext = new OfflineAudioContext(
      1,
      outputLength,
      SAMPLE_RATE,
    );
    const source = offlineContext.createBufferSource();
    source.buffer = decoded;
    source.connect(offlineContext.destination);
    source.start();

    return (await offlineContext.startRendering()).getChannelData(0).slice();
  } finally {
    await context.close();
  }
}

/** Creates normalized, overlapping model windows spanning the whole recording. */
export function prepareInferenceWindows(audio: Float32Array): Float32Array[] {
  if (audio.length === 0) {
    throw new Error("The audio recording is empty.");
  }

  if (audio.length <= WINDOW_SAMPLES) {
    const window = new Float32Array(WINDOW_SAMPLES);
    window.set(audio);
    return [normalizeWaveformForModel(window)];
  }

  const lastStart = audio.length - WINDOW_SAMPLES;
  const starts: number[] = [];
  for (let start = 0; start <= lastStart; start += HOP_SAMPLES / 2) {
    starts.push(start);
  }
  if (starts[starts.length - 1] !== lastStart) {
    if (lastStart - starts[starts.length - 1] < HOP_SAMPLES / 2) {
      starts[starts.length - 1] = lastStart;
    } else {
      starts.push(lastStart);
    }
  }

  return starts.map((start) =>
    normalizeWaveformForModel(
      audio.subarray(start, start + WINDOW_SAMPLES),
    ),
  );
}

/** Chooses the most consistently predicted digit across overlapping windows. */
export function selectMostConsistentPrediction(
  results: readonly InferenceResult[],
): InferenceResult {
  if (results.length === 0) {
    throw new Error("At least one window prediction is required.");
  }

  const votes = new Map<number, { count: number; confidenceTotal: number }>();
  let unknownConfidence = 0;
  for (const result of results) {
    if (result.digit === "Unknown") {
      unknownConfidence = Math.max(unknownConfidence, result.confidence);
      continue;
    }

    const vote = votes.get(result.digit) ?? { count: 0, confidenceTotal: 0 };
    vote.count += 1;
    vote.confidenceTotal += result.confidence;
    votes.set(result.digit, vote);
  }

  let winner: { digit: number; count: number; confidenceTotal: number } | null =
    null;
  for (const [digit, vote] of votes) {
    if (
      !winner ||
      vote.count > winner.count ||
      (vote.count === winner.count &&
        vote.confidenceTotal / vote.count >
          winner.confidenceTotal / winner.count)
    ) {
      winner = { digit, ...vote };
    }
  }

  if (!winner) {
    return { digit: "Unknown", confidence: unknownConfidence };
  }

  return {
    digit: winner.digit,
    confidence: winner.confidenceTotal / winner.count,
  };
}

/** Downsamples audio into min/max sample pairs for an SVG waveform trace. */
export function getWaveformEnvelope(
  audio: Float32Array,
  pointCount = 800,
): Array<{ min: number; max: number }> {
  const envelope: Array<{ min: number; max: number }> = [];
  for (let point = 0; point < pointCount; point += 1) {
    const start = Math.floor((point * audio.length) / pointCount);
    const end = Math.max(
      start + 1,
      Math.floor(((point + 1) * audio.length) / pointCount),
    );
    let min = 0;
    let max = 0;
    for (let index = start; index < Math.min(end, audio.length); index += 1) {
      min = Math.min(min, audio[index]);
      max = Math.max(max, audio[index]);
    }
    envelope.push({ min, max });
  }
  return envelope;
}
