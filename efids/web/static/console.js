"use strict";

const byId = (id) => document.getElementById(id);
const cohortNames = {validation: "Validation", full_test: "Full test", filtered_test: "Filtered test"};
const notes = {
  validation: "Validation records used for checkpoint selection by macro F1.",
  full_test: "All records in the frozen held-out test set.",
  filtered_test: "Held-out records after excluding scaled inputs also present in training or validation."
};
const state = {reports: null, model: null, cohort: "full_test", selected: "federated_global", busy: false};
const number = new Intl.NumberFormat("en-US");
const percent = (v) => (100 * v).toFixed(2) + "%";
const score = (v) => v.toFixed(3);

function modelName(name) {
  if (name === "federated_global") return "Federated global";
  if (name === "centralized") return "Centralized";
  return "Client " + name.split("_")[1];
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}

function page() {
  const analysis = window.location.hash === "#analysis";
  byId("overview").hidden = analysis;
  byId("analysis").hidden = !analysis;
  for (const [name, active] of [["overview", !analysis], ["analysis", analysis]]) {
    const link = byId("nav-" + name);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = (analysis ? "Record analysis" : "Performance overview") + " · EF-IDS";
}

function renderMetrics() {
  const {reports, cohort} = state;
  const models = reports.cohorts[cohort];
  if (!Object.hasOwn(models, state.selected)) state.selected = "federated_global";
  const selected = state.selected;
  const record = models[selected];
  const checkpoint = reports.checkpoints[selected];
  const options = Object.keys(models).map((name) => new Option(modelName(name), name));
  byId("model").replaceChildren(...options);
  byId("model").value = selected;
  document.querySelectorAll("[data-cohort]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.cohort === cohort));
  });
  byId("cohort-note").textContent = notes[cohort];
  byId("accuracy").textContent = percent(record.accuracy);
  byId("macro").textContent = record.macro_f1.toFixed(4);
  byId("rows").textContent = number.format(record.rows);
  byId("class-caption").textContent = [cohortNames[cohort], modelName(selected),
    checkpoint.unit + " " + checkpoint.selected].join(" · ");
  byId("compare-caption").textContent = cohortNames[cohort] + " · saved checkpoint scores";
  byId("comparison-note").textContent = cohort === "validation"
    ? "The training histories record validation scores for the centralized and federated global checkpoints."
    : "Each client is its local checkpoint from the selected federated round, scored on the same global test cohort.";

  const classes = reports.class_labels.map((label) => {
    const values = record.per_class[label];
    const row = element("tr");
    const name = element("th", label);
    name.scope = "row";
    const cell = element("td");
    const container = element("span", undefined, "score-cell");
    const track = element("span", undefined, "track");
    track.setAttribute("aria-hidden", "true");
    const bar = element("i");
    bar.style.width = (100 * values.f1) + "%";
    track.append(bar);
    container.append(track, element("span", score(values.f1)));
    cell.append(container);
    row.append(name, cell, element("td", score(values.precision)), element("td", score(values.recall)),
      element("td", number.format(values.support)));
    return row;
  });
  byId("classes").replaceChildren(...classes);
  const comparisons = Object.entries(models).map(([key, values]) => {
    const row = element("tr", undefined, key === selected ? "selected" : "");
    const name = element("th");
    name.scope = "row";
    const button = element("button", modelName(key), "model-link");
    button.type = "button";
    button.addEventListener("click", () => {
      state.selected = key;
      renderMetrics();
      byId("model").focus();
    });
    name.append(button);
    row.append(name, element("td", percent(values.accuracy)), element("td", values.macro_f1.toFixed(4)));
    return row;
  });
  byId("comparison").replaceChildren(...comparisons);
}

async function loadMetrics() {
  try {
    state.reports = await api("/api/metrics");
    renderMetrics();
    byId("metrics-message").hidden = true;
    byId("metrics-content").hidden = false;
  } catch (error) {
    byId("metrics-message").classList.add("error");
    byId("metrics-message").textContent = error.message;
  }
}

function updateControls() {
  const disabled = !state.model || state.busy;
  for (const id of ["submit", "example", "open-file"]) byId(id).disabled = disabled;
  byId("record").readOnly = state.busy;
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    state.model = health.model;
    byId("health").textContent = "Model ready";
    byId("health").classList.add("ready");
    byId("model-id").textContent = "Federated global · Round " + health.model.round;
    byId("input-hint").textContent = "Supply " + health.model.feature_columns.length +
      " raw values in bundle order, or use their exact feature names.";
    byId("schema").replaceChildren(...health.model.feature_columns.map((name) => element("li", name)));
  } catch (error) {
    byId("health").textContent = "Model unavailable";
    feedback(error.message, true);
  }
  updateControls();
}

function feedback(text, error = false) {
  byId("form-message").textContent = text;
  byId("form-message").classList.toggle("error", error);
}

function clearResult() {
  byId("result").hidden = true;
  byId("empty-result").hidden = false;
  feedback("");
}

function renderPrediction(data) {
  byId("verdict").textContent = data.status;
  byId("verdict").classList.toggle("attack", data.status === "ATTACK");
  byId("prediction-class").textContent = data.predicted_class;
  byId("confidence").textContent = percent(data.confidence) + " softmax confidence";
  byId("shap-title").textContent = "Top " + data.top_features.length + " features";
  const max = Math.max(...data.top_features.map((item) => Math.abs(item.contribution)));
  const bars = data.top_features.map(({feature, contribution}) => {
    const row = element("div", undefined, "shap-row");
    const track = element("span", undefined, "signed-track");
    track.setAttribute("aria-hidden", "true");
    const bar = element("i", undefined, contribution < 0 ? "negative" : "positive");
    bar.style.width = (max ? 50 * Math.abs(contribution) / max : 0) + "%";
    track.append(bar);
    const value = (contribution > 0 ? "+" : "") + contribution.toFixed(3);
    row.append(element("span", feature), track, element("span", value));
    return row;
  });
  byId("shap-bars").replaceChildren(...bars);
  const terms = [["Base logit", data.base_value], ["Predicted-class logit", data.logit],
    ["Reconstructed logit", data.reconstructed_logit], ["Absolute error", data.absolute_error]];
  byId("reconstruction").replaceChildren(...terms.flatMap(([name, value]) =>
    [element("dt", name), element("dd", value.toPrecision(6))]));
  byId("empty-result").hidden = true;
  byId("result").hidden = false;
}

byId("prediction-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.busy || !state.model) return;
  clearResult();
  state.busy = true;
  updateControls();
  feedback("Analyzing record…");
  try {
    const data = await api("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"},
      body: byId("record").value});
    renderPrediction(data);
    feedback("Analysis complete.");
  } catch (error) {
    feedback(error.message, true);
  } finally {
    state.busy = false;
    updateControls();
  }
});

byId("record").addEventListener("input", clearResult);
byId("example").addEventListener("click", () => {
  clearResult();
  byId("record").value = JSON.stringify({features: Array(state.model.feature_columns.length).fill(0)});
  byId("record").focus();
});
byId("open-file").addEventListener("click", () => byId("file").click());
byId("file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  clearResult();
  try {
    if (file.size > 128 * 1024) throw new Error("Choose a JSON file smaller than 128 KiB.");
    byId("record").value = await file.text();
    byId("record").focus();
  } catch (error) {
    feedback(error.message, true);
  }
  event.target.value = "";
});
byId("model").addEventListener("change", (event) => { state.selected = event.target.value; renderMetrics(); });
document.querySelectorAll("[data-cohort]").forEach((button) => {
  button.addEventListener("click", () => { state.cohort = button.dataset.cohort; renderMetrics(); });
});
window.addEventListener("hashchange", page);
page();
updateControls();
loadHealth();
loadMetrics();
