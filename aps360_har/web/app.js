"use strict";

const modeNames = {
  clean: "Both sensors",
  acc_only: "Accelerometer only",
  gyro_only: "Gyroscope only",
  all: "Compare all three modes",
};

const modeHints = {
  clean: "",
  acc_only: "If gyroscope data is unavailable, fill the last three columns with zeros.",
  gyro_only: "If accelerometer data is unavailable, fill the first three columns with zeros.",
  all: "To compare all three modes, use a CSV with data from both sensors.",
};

const activityNames = {
  WALKING: "Walking",
  WALKING_UPSTAIRS: "Walking upstairs",
  WALKING_DOWNSTAIRS: "Walking downstairs",
  SITTING: "Sitting",
  STANDING: "Standing",
  LAYING: "Lying down",
};

const formatScore = new Intl.NumberFormat("en-US", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const maxCsvBytes = 256 * 1024;

const views = document.getElementById("views");
const modelStatus = document.getElementById("model-status");
const modelVersion = document.getElementById("model-version");
const workspace = createView("prediction-template");
const find = (id) => workspace.querySelector(`#${id}`);
const form = find("prediction-form");
const picker = find("file-input");
const dropzone = find("dropzone");
const runButton = find("run-prediction");
const retryModel = find("retry-model");

let navigation;
let modelReady = false;
let selection = null;
let selectionRequest = null;
let predictionRequest = null;
let result = null;

function createView(templateId) {
  const view = document.createElement("div");
  view.className = "view-scroll";
  view.append(document.getElementById(templateId).content.cloneNode(true));
  return view;
}

function mountView(target, content) {
  target.className = "z-view app-view";
  target.append(content);
}

async function startNavigation() {
  if (typeof window.Zumly !== "function") {
    views.replaceChildren(workspace);
    return;
  }

  const zumly = new window.Zumly({
    mount: views,
    initialView: "prediction",
    views: {
      prediction: ({ target }) => mountView(target, workspace),
      results: ({ target }) => mountView(target, createResultView()),
    },
    depthNav: false,
    inputs: { click: false, keyboard: false, touch: false, wheel: false },
    transitions: { driver: "waapi", duration: 320, effects: ["brightness(.65)"] },
  });
  try {
    await zumly.init();
    navigation = zumly;
  } catch (error) {
    console.error("Zumly initialization failed", error);
    views.replaceChildren(workspace);
  }
}

function setMessage(element, message) {
  element.hidden = !message;
  element.textContent = message;
}

function selectedMode() {
  return form.elements.condition.value;
}

function selectedQuality() {
  return selection?.quality[selectedMode()];
}

function updateRunAction() {
  runButton.disabled = !modelReady || !selection || Boolean(selectionRequest || predictionRequest || selectedQuality()?.error);
  find("run-label").textContent = predictionRequest ? "Running…" : "Run prediction";
}

async function requestJson(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.error || "The local service returned no result. Restart the app and try again.");
  }
  return data;
}

function postCsv(path, file, signal) {
  return requestJson(path, {
    method: "POST",
    headers: { "Content-Type": "text/csv" },
    body: file,
    signal,
  });
}

async function refreshModel() {
  retryModel.disabled = true;
  modelReady = false;
  modelStatus.dataset.state = "connecting";
  modelStatus.textContent = "Connecting…";
  find("model-notice").hidden = true;
  updateRunAction();

  let data;
  try {
    data = await requestJson("/api/status", { cache: "no-store" });
  } catch {
    data = { ready: false, error: "Could not connect to the local service. Restart the app and check the model status again." };
  }

  modelReady = data.ready === true;
  modelVersion.textContent = data.model_version || "";
  modelVersion.title = modelVersion.textContent;
  modelVersion.hidden = !data.model_version;
  modelStatus.dataset.state = modelReady ? "ready" : "error";
  modelStatus.textContent = modelReady ? "Model ready" : "Model unavailable";
  if (!modelReady) {
    find("model-notice").hidden = false;
    setMessage(find("model-error"), data.error || "The model is unavailable. Check that you extracted the entire ZIP file.");
  }
  retryModel.disabled = false;
  updateRunAction();
  runExampleWhenReady();
}

function renderPreview({ headers, row_count, preview }) {
  const cells = headers.map((name) => {
    const header = document.createElement("th");
    header.scope = "col";
    header.textContent = name;
    return header;
  });
  const rows = preview.map((values) => {
    const row = document.createElement("tr");
    for (const value of values) {
      row.insertCell().textContent = String(Number(value.toPrecision(7)));
    }
    return row;
  });
  find("preview-headers").replaceChildren(...cells);
  find("preview-rows").replaceChildren(...rows);
  find("preview-title").textContent = `Input preview · First ${rows.length} rows`;
  find("preview").hidden = false;
  find("file-status").dataset.state = "valid";
  setMessage(find("file-status"), `CSV format valid · ${row_count} sample rows`);
}

function renderWarnings(list, warnings) {
  list.replaceChildren(...warnings.map((warning) => {
    const item = document.createElement("li");
    item.textContent = warning;
    return item;
  }));
  list.hidden = warnings.length === 0;
}

function renderSignalQuality() {
  const feedback = find("signal-feedback");
  const quality = selectedQuality();
  feedback.hidden = !quality;
  if (!quality) return;

  const { error, warnings } = quality;
  feedback.classList.toggle("notice-error", Boolean(error));
  feedback.classList.toggle("notice-warning", !error && warnings.length > 0);
  let summary = "Signal ready for this mode";
  if (error) summary = "Prediction unavailable in this mode";
  else if (warnings.length) summary = "Signal warnings";
  find("signal-summary").textContent = summary;
  setMessage(find("signal-error"), error || "");
  renderWarnings(find("signal-warnings"), warnings);
}

function clearPrediction() {
  predictionRequest?.abort();
  predictionRequest = null;
  result = null;
  setMessage(find("run-error"), "");
  setMessage(find("run-status"), "");
}

function readableError(error, networkMessage) {
  return error instanceof TypeError ? networkMessage : error.message;
}

async function selectCsv(getFile, isExample = false) {
  selectionRequest?.abort();
  const controller = new AbortController();
  selectionRequest = controller;
  selection = null;
  clearPrediction();
  find("preview").hidden = true;
  find("file-summary").hidden = false;
  find("file-name").textContent = "";
  find("file-status").dataset.state = "checking";
  setMessage(find("file-status"), isExample ? "Loading example…" : "Checking file…");
  setMessage(find("file-error"), "");
  renderSignalQuality();
  updateRunAction();

  try {
    const file = await getFile(controller.signal);
    if (selectionRequest !== controller) return;
    find("file-name").textContent = file.name;
    if (file.size > maxCsvBytes) {
      throw new Error("The CSV exceeds 256 KiB. Export one window with 128 sample rows and 6 columns, then try again.");
    }
    setMessage(find("file-status"), "Checking file…");

    const data = await postCsv("/api/validate", file, controller.signal);
    if (selectionRequest !== controller) return;
    renderPreview(data);
    selection = { file, quality: data.signal_quality, isExample, runExample: isExample };
  } catch (error) {
    if (selectionRequest !== controller) return;
    setMessage(find("file-status"), "");
    setMessage(find("file-error"), readableError(error, "Could not check the file. Make sure the app is running, then choose the file again."));
  } finally {
    if (selectionRequest === controller) {
      selectionRequest = null;
      renderSignalQuality();
      updateRunAction();
    }
  }
  runExampleWhenReady();
}

function runExampleWhenReady() {
  if (selection?.runExample && !runButton.disabled) {
    selection.runExample = false;
    void runPrediction();
  }
}

async function runPrediction() {
  if (runButton.disabled) return;
  const condition = selectedMode();
  const { file, isExample } = selection;
  const controller = new AbortController();
  predictionRequest = controller;
  setMessage(find("run-error"), "");
  setMessage(find("run-status"), "Running the model on this device…");
  updateRunAction();

  try {
    const data = await postCsv(`/api/predict?condition=${condition}`, file, controller.signal);
    if (predictionRequest !== controller) return;
    result = {
      modelVersion: data.model_version,
      predictions: data.predictions,
      warnings: data.signal_quality.warnings,
      source: file.name,
      isExample,
    };
    setMessage(find("run-status"), "");
    if (navigation) {
      await navigation.zoomTo("results");
    } else {
      views.replaceChildren(createResultView());
    }
    views.querySelector("#result-heading")?.focus({ preventScroll: true });
  } catch (error) {
    if (predictionRequest !== controller) return;
    setMessage(find("run-status"), "");
    setMessage(find("run-error"), readableError(error, "Could not reach the local service. Make sure the app is running, then try again."));
  } finally {
    if (predictionRequest === controller) {
      predictionRequest = null;
      updateRunAction();
    }
  }
}

function createResultView() {
  const view = createView("results-template");
  view.querySelector("#result-filename").textContent = result.source;
  view.querySelector("#result-version").textContent = result.modelVersion;
  view.querySelector("#result-expected").hidden = !result.isExample;
  const activities = new Set(result.predictions.map(({ activity }) => activity));
  view.querySelector("#result-disagreement").hidden = activities.size < 2;
  view.querySelector("#result-quality").hidden = result.warnings.length === 0;
  renderWarnings(view.querySelector("#result-warnings"), result.warnings);
  const grid = view.querySelector("#result-predictions");

  for (const item of result.predictions) {
    const card = document.getElementById("result-card-template").content.cloneNode(true);
    const score = formatScore.format(item.score);
    card.querySelector(".result-mode").textContent = modeNames[item.condition];
    card.querySelector(".result-activity").textContent = activityNames[item.activity] || item.activity;
    card.querySelector(".score-value").textContent = score;
    card.querySelector("meter").value = item.score;
    grid.append(card);
  }

  view.querySelector("#download-results").addEventListener("click", () => downloadResults(result));
  view.querySelector("#back-to-prediction").addEventListener("click", async () => {
    if (navigation) {
      await navigation.zoomOut();
    } else {
      views.replaceChildren(workspace);
    }
    runButton.focus({ preventScroll: true });
  });
  return view;
}

function csvCell(value) {
  const text = String(value);
  const safe = /^[\t\r\n]|^\s*[=+@-]/.test(text) ? `'${text}` : text;
  return `"${safe.replaceAll('"', '""')}"`;
}

function downloadResults({ source, modelVersion, predictions }) {
  const rows = predictions.map(({ condition, activity, score }) =>
    [source, modelVersion, condition, activity].map(csvCell).concat(score).join(","),
  );
  const csv = ["source_file,model_version,condition,activity,score", ...rows].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv, "\r\n"], { type: "text/csv;charset=utf-8" }));
  const stem = source.replace(/\.csv$/i, "").replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_").slice(0, 80);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${stem || "C192"}-predictions.csv`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function readExample(signal) {
  const response = await fetch("/example.csv", { signal });
  if (!response.ok) {
    throw new Error("Could not load the example. Extract the ZIP again or choose your own CSV.");
  }
  return new File([await response.blob()], "example.csv", { type: "text/csv" });
}

find("choose-file").addEventListener("click", () => picker.click());
picker.addEventListener("change", () => {
  const file = picker.files[0];
  picker.value = "";
  if (file) void selectCsv(() => file);
});
find("use-example").addEventListener("click", () => void selectCsv(readExample, true));
retryModel.addEventListener("click", () => void refreshModel());

dropzone.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  dropzone.classList.add("is-dragging");
});
dropzone.addEventListener("dragleave", (event) => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("is-dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
  const files = event.dataTransfer.files;
  if (files.length === 1) {
    const file = files[0];
    void selectCsv(() => file);
  } else if (files.length > 1) {
    void selectCsv(() => { throw new Error("Drop one CSV file at a time."); });
  }
});
for (const eventName of ["dragover", "drop"]) {
  window.addEventListener(eventName, (event) => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}

form.addEventListener("change", (event) => {
  if (event.target.name !== "condition") return;
  clearPrediction();
  setMessage(find("mode-hint"), modeHints[selectedMode()]);
  renderSignalQuality();
  updateRunAction();
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  void runPrediction();
});

void startNavigation().then(refreshModel);
