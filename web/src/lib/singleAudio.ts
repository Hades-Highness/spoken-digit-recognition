import {
  HOP_SAMPLES,
  SAMPLE_RATE,
  WINDOW_SAMPLES,
  type InferenceResult,
} from "./onnxInference";
import { normalizeWaveformForModel } from "./audioNormalization";

const VAD_FRAME_SAMPLES = SAMPLE_RATE / 50;
const VAD_RMS_THRESHOLD = 0.03;
const VAD_CONTEXT_SAMPLES = SAMPLE_RATE / 10;

type SpeechWindow = {
  audio: Float32Array;
  hasLeadingContext: boolean;
};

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

function createAudioWindows(audio: Float32Array): Float32Array[] {
  if (audio.length === 0) {
    throw new Error("The audio recording is empty.");
  }

  if (audio.length <= WINDOW_SAMPLES) {
    const window = new Float32Array(WINDOW_SAMPLES);
    window.set(audio);
    return [window];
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
    audio.slice(start, start + WINDOW_SAMPLES),
  );
}

function findSpeechWithContext(audio: Float32Array): SpeechWindow | null {
  if (audio.length === 0) {
    return null;
  }

  const normalized = normalizeWaveformForModel(audio);
  let firstActiveSample = -1;
  let lastActiveSample = -1;

  for (let start = 0; start < normalized.length; start += VAD_FRAME_SAMPLES) {
    const end = Math.min(start + VAD_FRAME_SAMPLES, normalized.length);
    let squaredTotal = 0;
    for (let index = start; index < end; index += 1) {
      squaredTotal += normalized[index] * normalized[index];
    }

    const rms = Math.sqrt(squaredTotal / (end - start));
    if (rms >= VAD_RMS_THRESHOLD) {
      if (firstActiveSample < 0) {
        firstActiveSample = start;
      }
      lastActiveSample = end;
    }
  }

  if (firstActiveSample < 0) {
    return null;
  }

  const start = Math.max(0, firstActiveSample - VAD_CONTEXT_SAMPLES);
  const end = Math.min(
    audio.length,
    lastActiveSample + VAD_CONTEXT_SAMPLES,
  );
  return {
    audio: audio.slice(start, end),
    hasLeadingContext: firstActiveSample >= VAD_CONTEXT_SAMPLES,
  };
}

function prepareModelWindows(audio: Float32Array): Float32Array[] {
  return createAudioWindows(audio).map(normalizeWaveformForModel);
}

/** Creates normalized model windows around speech, retaining 100 ms of context. */
export function prepareInferenceWindows(audio: Float32Array): Float32Array[] {
  const sourceWindows = createAudioWindows(audio);
  const speechCandidates = sourceWindows.flatMap((window) => {
    const speech = findSpeechWithContext(window);
    return speech ? [{ speech, windows: prepareModelWindows(speech.audio) }] : [];
  });
  // A later window can start mid-word; prefer one that contains the word onset.
  const completeSpeechWindows = speechCandidates.filter(
    (candidate) => candidate.speech.hasLeadingContext,
  );
  const selectedSpeechWindows =
    completeSpeechWindows.length > 0 ? completeSpeechWindows : speechCandidates;
  const speechWindows = selectedSpeechWindows.flatMap(
    (candidate) => candidate.windows,
  );

  return speechWindows.length > 0
    ? speechWindows
    : sourceWindows.map(normalizeWaveformForModel);
}

/** Returns no window for silence, so live listening does not vote on silence. */
export function prepareSpeechInferenceWindows(
  audio: Float32Array,
): Float32Array[] {
  const speech = findSpeechWithContext(audio);
  return speech ? prepareModelWindows(speech.audio) : [];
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
