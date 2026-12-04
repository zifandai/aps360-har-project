import {
  CAPTURE_DURATION_MS,
  COUNTDOWN_SECONDS,
  readMotionSample,
  prepareCapture,
} from "./signal.mjs";

const panel = document.querySelector(".capture-panel");
const phaseLabel = document.querySelector("#phase-label");
const statusMessage = document.querySelector("#status-message");
const dialValue = document.querySelector("#dial-value");
const dialUnit = document.querySelector("#dial-unit");
const quality = document.querySelector("#quality");
const sampleRate = document.querySelector("#sample-rate");
const maxGap = document.querySelector("#max-gap");
const exportPanel = document.querySelector("#export-panel");
const exportFilename = document.querySelector("#export-filename");
const downloadLink = document.querySelector("#download-link");
const shareButton = document.querySelector("#share-button");
const shareStatus = document.querySelector("#share-status");
const startButton = document.querySelector("#start-button");
const SENSOR_CHECK_TIMEOUT_MS = 2500;
const captureSeconds = (CAPTURE_DURATION_MS / 1000).toFixed(1);
const idleInstruction = `Recording starts after a ${COUNTDOWN_SECONDS}-second countdown. Keep doing the same activity until recording ends.`;

const phases = {
  idle: ["Ready to capture", "Start capture", false],
  permission: ["Waiting for permission", "Waiting for permission…", true],
  checking: ["Checking motion sensors", "Cancel capture", false],
  countdown: ["Get ready", "Cancel capture", false],
  recording: ["Recording", "Cancel capture", false],
  ready: ["Recording complete", "Record again", false],
  cancelled: ["Capture cancelled", "Start capture", false],
  error: ["Capture failed", "Try again", false],
};

const qualityErrors = {
  "no-motion": "No motion readings arrived. Open this page directly in iPhone Safari and check its motion permission.",
  "invalid-samples": "Could not read all six motion axes. Reopen the page in iPhone Safari, allow motion access, and try again.",
  "insufficient-duration": "The recording was too short. Keep this page visible and try again.",
  "low-sample-rate": "The sample rate was too low. Turn off Low Power Mode and try again.",
  "sample-gap": "There was a long gap in the sensor data. Keep the screen on and this page visible, then try again.",
};

let activeSession = null;
let fileToShare = null;
let downloadUrl = null;
let audio = null;

function setPhase(phase, message) {
  const [label, buttonText, disabled] = phases[phase];
  panel.dataset.phase = phase;
  phaseLabel.textContent = label;
  if (startButton.textContent !== buttonText) startButton.textContent = buttonText;
  startButton.setAttribute("aria-disabled", String(disabled));
  if (statusMessage.textContent !== message) statusMessage.textContent = message;
}

function setDial(value, unit, progress = 0) {
  if (dialValue.textContent !== value) dialValue.textContent = value;
  if (dialUnit.textContent !== unit) dialUnit.textContent = unit;
  panel.style.setProperty("--signal-progress", `${progress}%`);
}

function showQuality(details) {
  quality.hidden = !details;
  if (!details) return;
  sampleRate.textContent = `${details.sampleRateHz.toFixed(1)} Hz`;
  maxGap.textContent = `${details.maxGapMs.toFixed(1)} ms`;
}

function stopListening(session) {
  clearTimeout(session.timer);
  session.timer = null;
  if (session.motionListener) {
    window.removeEventListener("devicemotion", session.motionListener);
    session.motionListener = null;
  }
}

function stopSession(session) {
  stopListening(session);
  session.samples.length = 0;
  activeSession = null;
}

function keepFileMessage(message) {
  return downloadUrl ? `${message} Your last successful CSV is still available below.` : message;
}

function captureFailed(session, message, details = null) {
  stopSession(session);
  setDial("—", "Try again");
  showQuality(details);
  setPhase("error", keepFileMessage(message));
}

function enableTones() {
  const Audio = window.AudioContext ?? window.webkitAudioContext;
  if (!Audio) return;

  try {
    audio ??= new Audio();
    if (audio.state !== "running") void audio.resume().catch(() => {});
  } catch {
    // Recording also works without audio.
  }
}

function playTone(frequency) {
  if (audio?.state !== "running") return;

  try {
    const oscillator = audio.createOscillator();
    const volume = audio.createGain();
    const now = audio.currentTime;
    oscillator.frequency.value = frequency;
    volume.gain.setValueAtTime(0.12, now);
    volume.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
    oscillator.connect(volume).connect(audio.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.18);
  } catch {
    // An interrupted audio context does not affect sensor capture.
  }
}

function showExport(result) {
  const filename = `c192-iphone-${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
  const csvBytes = new TextEncoder().encode(result.csv);
  const options = { type: "text/csv" };
  const blob = typeof File === "function"
    ? new File([csvBytes], filename, options)
    : new Blob([csvBytes], options);
  const nextUrl = URL.createObjectURL(blob);
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = nextUrl;
  downloadLink.href = downloadUrl;
  downloadLink.download = filename;
  exportFilename.textContent = filename;
  fileToShare = null;
  shareButton.hidden = true;
  shareStatus.textContent = "";

  try {
    if (typeof navigator.share === "function" && navigator.canShare?.({ files: [blob] })) {
      fileToShare = blob;
      shareButton.hidden = false;
    }
  } catch {
    // Keep the download available when the browser cannot share this file.
  }

  exportPanel.hidden = false;
  showQuality(result);
  setDial(String(result.rows.length), "CSV rows", 100);
  setPhase("ready", "Your CSV is ready. Download it below to continue on Windows.");
}

function completeCapture(session) {
  if (activeSession !== session) return;

  if (session.samples.length === 0) {
    const code = session.receivedIncompleteData ? "invalid-samples" : "no-motion";
    captureFailed(session, qualityErrors[code]);
    playTone(360);
    return;
  }

  try {
    const result = prepareCapture(session.samples);
    showExport(result);
    stopSession(session);
    playTone(880);
  } catch (error) {
    const code = error.code === "insufficient-duration" && session.receivedIncompleteData
      ? "invalid-samples"
      : error.code;
    captureFailed(session, qualityErrors[code] ?? "Could not create the CSV. Record again.", error.quality);
    playTone(360);
  }
}

function beginRecording(session) {
  setDial(captureSeconds, "sec left");
  setPhase("recording", "Keep doing the same activity. The CSV will be ready when recording ends.");

  session.motionListener = (event) => {
    const sample = readMotionSample(event);
    if (!sample) {
      session.receivedIncompleteData = true;
      return;
    }

    const previous = session.samples[session.samples.length - 1];
    if (previous && sample.timeMs <= previous.timeMs) return;

    session.samples.push(sample);
    const elapsed = sample.timeMs - session.samples[0].timeMs;
    if (elapsed >= CAPTURE_DURATION_MS) {
      completeCapture(session);
      return;
    }
    const remaining = (CAPTURE_DURATION_MS - elapsed) / 1000;
    setDial(remaining.toFixed(1), "sec left", (elapsed / CAPTURE_DURATION_MS) * 100);
  };

  window.addEventListener("devicemotion", session.motionListener, { passive: true });
  // Allow the first sensor reading time to arrive, and end promptly if readings stop.
  session.timer = setTimeout(() => completeCapture(session), CAPTURE_DURATION_MS + 1000);
  playTone(720);
}

function beginCountdown(session) {
  const countdownMs = COUNTDOWN_SECONDS * 1000;
  const deadline = performance.now() + countdownMs;
  setPhase("countdown", `Recording starts in ${COUNTDOWN_SECONDS} seconds. Fasten your iPhone at your waist.`);

  function tick() {
    if (activeSession !== session) return;
    const remaining = deadline - performance.now();

    if (remaining <= 0) {
      beginRecording(session);
      return;
    }

    const seconds = Math.ceil(remaining / 1000);
    setDial(String(seconds), "Countdown", (1 - remaining / countdownMs) * 100);
    session.timer = setTimeout(tick, remaining - (seconds - 1) * 1000);
  }

  tick();
}

function checkSensors(session) {
  setDial("…", "Reading sensors");
  setPhase("checking", "Waiting for three accelerometer and three gyroscope readings.");
  session.motionListener = (event) => {
    if (!readMotionSample(event)) {
      session.receivedIncompleteData = true;
      return;
    }
    stopListening(session);
    session.receivedIncompleteData = false;
    beginCountdown(session);
  };
  window.addEventListener("devicemotion", session.motionListener, { passive: true });
  session.timer = setTimeout(() => {
    const code = session.receivedIncompleteData ? "invalid-samples" : "no-motion";
    captureFailed(session, qualityErrors[code]);
  }, SENSOR_CHECK_TIMEOUT_MS);
}

async function startCapture() {
  if (activeSession) return;
  showQuality(null);

  const session = {
    samples: [],
    timer: null,
    motionListener: null,
    receivedIncompleteData: false,
  };
  activeSession = session;

  if (!window.isSecureContext) {
    captureFailed(session, "Open this page over HTTPS to access the motion sensors.");
    return;
  }

  const MotionEvent = window.DeviceMotionEvent;
  if (!MotionEvent) {
    captureFailed(session, "This browser cannot read motion sensors. Open this page in Safari on your iPhone.");
    return;
  }

  setDial(captureSeconds, "sec to record");
  setPhase("permission", "If Safari asks for motion and orientation access, tap Allow.");

  try {
    const permission = typeof MotionEvent.requestPermission === "function"
      ? MotionEvent.requestPermission()
      : "granted";
    enableTones();

    const permissionStatus = await permission;
    if (activeSession !== session) return;
    if (permissionStatus !== "granted") {
      captureFailed(session, "Motion access was denied. Allow motion and orientation access in Safari and try again.");
      return;
    }
    if (document.visibilityState !== "visible") {
      captureFailed(session, "This page went into the background. Return to it and start a new recording.");
      return;
    }
    checkSensors(session);
  } catch {
    if (activeSession === session) {
      captureFailed(session, "Could not access the motion sensors. Check Safari’s site permissions and try again.");
    }
  }
}

function cancelCapture() {
  stopSession(activeSession);
  setDial(captureSeconds, "sec to record");
  setPhase("cancelled", keepFileMessage("The capture was cancelled. Start again when you are ready."));
}

function stopBackgroundCapture() {
  if (!activeSession) return;
  captureFailed(activeSession, "Recording stopped because this page went into the background. Try again.");
}

startButton.addEventListener("click", () => {
  if (!activeSession) void startCapture();
  else if (panel.dataset.phase !== "permission") cancelCapture();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && panel.dataset.phase !== "permission") stopBackgroundCapture();
});
window.addEventListener("pagehide", stopBackgroundCapture);

shareButton.addEventListener("click", async () => {
  const file = fileToShare;
  if (!file) return;
  shareStatus.textContent = "";
  try {
    await navigator.share({ files: [file] });
  } catch (error) {
    if (file === fileToShare && error.name !== "AbortError") {
      shareStatus.textContent = "Could not open the share menu. You can still download the CSV.";
    }
  }
});

setPhase("idle", idleInstruction);
setDial(captureSeconds, "sec to record");
startButton.disabled = false;
