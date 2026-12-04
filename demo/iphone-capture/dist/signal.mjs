export const CAPTURE_DURATION_MS = 4000;
export const COUNTDOWN_SECONDS = 3;

const WINDOW_SAMPLES = 128;
const SAMPLE_STEP_MS = 20;
const WINDOW_DURATION_MS = WINDOW_SAMPLES * SAMPLE_STEP_MS;
const MIN_CAPTURE_SPAN_MS = 3800;
const MIN_SAMPLE_RATE_HZ = 45;
const MAX_SAMPLE_GAP_MS = 60;
const GRAVITY_MS2 = 9.80665;
const RADIANS_PER_DEGREE = Math.PI / 180;
const CHANNEL_COUNT = 6;
const CSV_HEADER = "total_acc_x,total_acc_y,total_acc_z,body_gyro_x,body_gyro_y,body_gyro_z";

// Third-order Butterworth low-pass at 20 Hz, designed for a 50 Hz grid.
const BUTTERWORTH_B = [0.5276243825019432, 1.5828731475058295, 1.5828731475058295, 0.5276243825019432];
const BUTTERWORTH_A = [1, 1.7600418803431688, 1.1828932620378305, 0.2780599176345464];

export class CaptureError extends Error {
  constructor(code, message, quality = null) {
    super(message);
    this.name = "CaptureError";
    this.code = code;
    this.quality = quality;
  }
}

export function readMotionSample(event) {
  const timeMs = event?.timeStamp;
  const acceleration = event?.accelerationIncludingGravity;
  const rotation = event?.rotationRate;
  if (!Number.isFinite(timeMs) || timeMs < 0 || !acceleration || !rotation) {
    return null;
  }

  const values = [acceleration.x, acceleration.y, acceleration.z, rotation.alpha, rotation.beta, rotation.gamma];
  return values.every(Number.isFinite) ? { timeMs, values } : null;
}

export function prepareCapture(samples) {
  if (!Array.isArray(samples)) {
    throw new CaptureError("invalid-samples", "Expected an array of six-axis motion samples.");
  }

  const observations = [];
  let maxGapMs = 0;
  for (const sample of samples) {
    if (!sample || !Number.isFinite(sample.timeMs) || sample.timeMs < 0
      || !Array.isArray(sample.values) || sample.values.length !== CHANNEL_COUNT
      || !Array.from(sample.values).every(Number.isFinite)) {
      throw new CaptureError("invalid-samples", "A motion sample has an invalid timestamp or missing axis.");
    }

    const previous = observations[observations.length - 1];
    if (previous) {
      const gapMs = sample.timeMs - previous.timeMs;
      if (gapMs < 0) {
        throw new CaptureError("invalid-samples", "Motion timestamps must be in chronological order.");
      }
      if (gapMs === 0) {
        continue;
      }
      maxGapMs = Math.max(maxGapMs, gapMs);
    }
    observations.push(sample);
  }

  const firstMs = observations[0]?.timeMs;
  const lastMs = observations[observations.length - 1]?.timeMs;
  const spanMs = lastMs - firstMs;
  const quality = observations.length > 1
    ? { sampleRateHz: (observations.length - 1) * 1000 / spanMs, maxGapMs }
    : null;
  if (!Number.isFinite(spanMs) || spanMs < MIN_CAPTURE_SPAN_MS) {
    throw new CaptureError("insufficient-duration", "The recording does not cover enough time to make a window.", quality);
  }
  if (maxGapMs > MAX_SAMPLE_GAP_MS) {
    throw new CaptureError("sample-gap", `A ${Math.round(maxGapMs)} ms gap interrupted the motion recording.`, quality);
  }

  const { sampleRateHz } = quality;
  if (sampleRateHz < MIN_SAMPLE_RATE_HZ) {
    throw new CaptureError("low-sample-rate", `The motion event rate was ${sampleRateHz.toFixed(1)} Hz.`, quality);
  }

  // Anchor the grid to the center crop, retaining available context on both sides.
  const cropStartMs = firstMs + (spanMs - WINDOW_DURATION_MS) / 2;
  const leftContext = Math.floor((cropStartMs - firstMs) / SAMPLE_STEP_MS);
  const finalGridIndex = Math.floor((lastMs - cropStartMs) / SAMPLE_STEP_MS);
  const grid = [];
  let before = 0;

  // Safari exposes Core Motion acceleration with the opposite sign of the Android
  // specific-force convention used for training. The gyro is right-handed X/Y/Z.
  // Check both assumptions on the target phone before relying on predictions.
  const unitScales = [
    -1 / GRAVITY_MS2, -1 / GRAVITY_MS2, -1 / GRAVITY_MS2,
    RADIANS_PER_DEGREE, RADIANS_PER_DEGREE, RADIANS_PER_DEGREE,
  ];
  for (let index = -leftContext; index <= finalGridIndex; index++) {
    const timeMs = cropStartMs + index * SAMPLE_STEP_MS;
    while (before < observations.length - 2 && observations[before + 1].timeMs < timeMs) {
      before++;
    }
    const start = observations[before];
    const end = observations[before + 1];
    const fraction = (timeMs - start.timeMs) / (end.timeMs - start.timeMs);
    grid.push(unitScales.map((scale, channel) => {
      const value = (1 - fraction) * start.values[channel] + fraction * end.values[channel];
      return scale * value;
    }));
  }

  const conditionedChannels = unitScales.map((_, channel) => condition(grid.map(row => row[channel])));
  const timestampsMs = Array.from({ length: WINDOW_SAMPLES }, (_, index) => index * SAMPLE_STEP_MS);
  const rows = timestampsMs.map((_, index) => conditionedChannels.map(channel => channel[leftContext + index]));
  if (!rows.every(row => row.every(Number.isFinite))) {
    throw new CaptureError("invalid-samples", "The processed motion values are outside the supported numeric range.", quality);
  }

  const csv = [CSV_HEADER, ...rows.map(row => row.join(","))].join("\n") + "\n";
  return { csv, rows, sampleRateHz, maxGapMs, timestampsMs };
}

function condition(channel) {
  // Replicate endpoints for the three-point median. Start the causal low-pass in
  // steady state at the first median value, then discard the recording edges.
  const lastIndex = channel.length - 1;
  const median = channel.map((value, index) => {
    const previous = channel[Math.max(0, index - 1)];
    const next = channel[Math.min(lastIndex, index + 1)];
    return Math.max(Math.min(previous, value), Math.min(Math.max(previous, value), next));
  });

  const filtered = [];
  for (let index = 0; index < median.length; index++) {
    let value = BUTTERWORTH_B[0] * median[index];
    for (let delay = 1; delay < BUTTERWORTH_B.length; delay++) {
      const earlier = index - delay;
      value += BUTTERWORTH_B[delay] * (median[earlier] ?? median[0]);
      value -= BUTTERWORTH_A[delay] * (filtered[earlier] ?? median[0]);
    }
    filtered.push(value);
  }
  return filtered;
}
