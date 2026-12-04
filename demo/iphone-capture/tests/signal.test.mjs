import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { CaptureError, prepareCapture, readMotionSample } from '../dist/signal.mjs';

const channelHeader = 'total_acc_x,total_acc_y,total_acc_z,body_gyro_x,body_gyro_y,body_gyro_z';
const siblingTemplate = new URL('../../../aps360_har/web/template.csv', import.meta.url);

function jitteredSamples(valueAt, { rateHz = 60, durationMs = 4000, jitterMs = 1 } = {}) {
  const interval = 1000 / rateHz;
  return Array.from({ length: Math.floor(durationMs / interval) + 1 }, (_, index) => {
    const timeMs = 8500 + index * interval + jitterMs * Math.sin(index * 0.7);
    return { timeMs, values: valueAt((timeMs - 8500) / 1000) };
  });
}

function checkError(samples, code, checkQuality) {
  assert.throws(() => prepareCapture(samples), (error) => {
    assert.ok(error instanceof CaptureError);
    assert.equal(error.code, code);
    checkQuality?.(error.quality);
    return true;
  });
}

test('reads Safari motion events in their native units and preserves zero values', () => {
  const event = {
    timeStamp: 31000.5,
    accelerationIncludingGravity: { x: -9.80665, y: 0, z: 2 },
    rotationRate: { alpha: 90, beta: 0, gamma: -180 },
  };
  assert.deepEqual(readMotionSample(event), {
    timeMs: 31000.5,
    values: [-9.80665, 0, 2, 90, 0, -180],
  });
  assert.equal(readMotionSample({ ...event, timeStamp: Infinity }), null);
  assert.equal(readMotionSample({ ...event, rotationRate: null }), null);
  assert.equal(readMotionSample({ ...event, rotationRate: { ...event.rotationRate, gamma: null } }), null);
  assert.equal(readMotionSample({
    ...event,
    accelerationIncludingGravity: { ...event.accelerationIncludingGravity, y: NaN },
  }), null);
});

test('exports one jittered capture as 128 six-axis rows on a 20 ms grid', () => {
  const samples = jitteredSamples((time) => [
    -9.80665,
    Math.sin(time * 8),
    0.3,
    90 * Math.cos(time * 4),
    0,
    15 * Math.sin(time * 4),
  ]);
  const result = prepareCapture(samples);
  assert.ok(result.sampleRateHz > 59 && result.sampleRateHz < 61);
  assert.ok(result.maxGapMs > 16 && result.maxGapMs < 20);
  assert.deepEqual([...result.timestampsMs], Array.from({ length: 128 }, (_, index) => index * 20));
  assert.equal(result.csv.includes("\r"), false);
  assert.ok(result.csv.endsWith("\n"));
  const [header, ...lines] = result.csv.slice(0, -1).split("\n");
  assert.equal(header, channelHeader);
  assert.equal(lines.length, 128);
  assert.equal(result.rows.length, 128);
  for (const [index, line] of lines.entries()) {
    const cells = line.split(',');
    assert.equal(cells.length, 6);
    assert.equal(result.rows[index].length, 6);
    for (const [axis, cell] of cells.entries()) {
      const number = Number(cell);
      assert.ok(cell.trim() && Number.isFinite(number));
      assert.ok(Math.abs(number - result.rows[index][axis]) < 1e-6);
    }
  }
  assert.ok(Math.abs(result.rows[0][1] - result.rows.at(-1)[1]) > 0.01);
});

test('inverts Safari acceleration, converts both units and preserves gyro axis order and sign', () => {
  const samples = jitteredSamples(() => [-9.80665, 4.903325, -2.4516625, 90, -180, 45]);
  const result = prepareCapture(samples);
  const expected = [1, -0.5, 0.25, Math.PI / 2, -Math.PI, Math.PI / 4];
  for (const row of result.rows) {
    for (const [axis, value] of row.entries()) {
      assert.ok(Math.abs(value - expected[axis]) < 1e-6, 'axis ' + axis + ' measured ' + value);
    }
  }
});

test('attenuates near-Nyquist motion more than motion within the passband', () => {
  const samples = jitteredSamples((time) => [
    0,
    0,
    -9.80665,
    Math.sin(2 * Math.PI * 5 * time) * 90,
    Math.sin(2 * Math.PI * 23 * time) * 90,
    0,
  ], { rateHz: 50, jitterMs: 0 });
  const { rows } = prepareCapture(samples);
  const rms = (axis) => Math.sqrt(rows.reduce((sum, row) => sum + row[axis] ** 2, 0) / rows.length);
  assert.ok(rms(3) > 0.75);
  assert.ok(rms(4) < rms(3) / 3);
});

test('rejects a short capture, a long gap, and sustained low rate', () => {
  const still = () => [0, 0, -9.80665, 0, 0, 0];
  checkError(jitteredSamples(still, { durationMs: 2500 }), 'insufficient-duration');
  const samples = jitteredSamples(still);
  checkError(samples.filter(({ timeMs }) => timeMs < 10000 || timeMs > 10100), 'sample-gap');
  checkError(jitteredSamples(still, { rateHz: 35 }), 'low-sample-rate');
});

test('reports measured rate and longest gap for failed captures', () => {
  const still = () => [0, 0, -9.80665, 0, 0, 0];
  const samples = jitteredSamples(still, { rateHz: 50, jitterMs: 0 });
  checkError(samples.slice(0, 100), 'insufficient-duration', (quality) => {
    assert.deepEqual(quality, { sampleRateHz: 50, maxGapMs: 20 });
  });
  checkError(samples.filter(({ timeMs }) => timeMs < 10000 || timeMs > 10100), 'sample-gap', (quality) => {
    assert.deepEqual(quality, { sampleRateHz: 48.5, maxGapMs: 140 });
  });
  checkError(samples.filter((_, index) => index % 2 === 0), 'low-sample-rate', (quality) => {
    assert.deepEqual(quality, { sampleRateHz: 25, maxGapMs: 40 });
  });
  checkError(samples.slice(0, 1), 'insufficient-duration', (quality) => assert.equal(quality, null));
});

test('rejects backwards timestamps and invalid six-axis readings', () => {
  const still = () => [0, 0, -9.80665, 0, 0, 0];
  const invalid = jitteredSamples(still);
  invalid[20].values[0] = null;
  checkError(invalid, 'invalid-samples');
  const backwards = jitteredSamples(still);
  backwards[20].timeMs = backwards[19].timeMs - 1;
  checkError(backwards, 'invalid-samples');
});

test('matches the existing C192 CSV template when the predictor project is present', {
  skip: !existsSync(siblingTemplate),
}, () => {
  const samples = jitteredSamples(() => [0, 0, -9.80665, 0, 0, 0]);
  const expected = readFileSync(siblingTemplate, 'utf8').split(/\r?\n/, 1)[0];
  assert.equal(prepareCapture(samples).csv.split(/\r?\n/, 1)[0], expected);
});
