/**
 * results.js - Real-time client for Cross-Defense Evaluation, Side-by-Side Comparison & Impact Summary
 */

let currentSelectedDefense = "afp";
let latestResultsData = null;
let baseChart = null;
let raChart = null;
let baseRaComparisonChart = null;
let configComparisonChart = null;
let sensitivityEvidenceSort = { key: null, direction: "asc" };
const LIVE_BATCH_ATTACKS = 5;
let appendixBatchData = { batches: [], summary: null };
let appendixBatchChart = null;
let appendixBatchChartMetric = null;
let focusedAppendixBatch = null;
let b2ExperimentPollTimer = null;
let b2ResultRows = null;
let b2ResultsChart = null;
let liveBenchmarkCollecting = false;
let liveBenchmarkRunStarted = false;
let liveBenchmarkDefense = null;
let liveBenchmarkCounts = { sample_count: 0, tp: 0, fp: 0, tn: 0, fn: 0 };

let baseFeedEvents = [];
let raFeedEvents = [];

// Curated 10k batch reference timeline curves for each defense
const REFERENCE_TIMELINES = {
  afp: {
    base: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.772, 0.775, 0.779, 0.776, 0.781, 0.774, 0.780, 0.778],
      intensity: [0.00030, 0.00030, 0.00030, 0.00030, 0.00030, 0.00030, 0.00030, 0.00030]
    },
    ra: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.890, 0.865, 0.835, 0.875, 0.910, 0.885, 0.915, 0.894],
      intensity: [0.00003, 0.00012, 0.00030, 0.00018, 0.00005, 0.00010, 0.00003, 0.00003]
    }
  },
  rs: {
    base: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.792, 0.795, 0.798, 0.794, 0.797, 0.795, 0.799, 0.796],
      intensity: [0.00020, 0.00020, 0.00020, 0.00020, 0.00020, 0.00020, 0.00020, 0.00020]
    },
    ra: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.932, 0.908, 0.880, 0.915, 0.942, 0.920, 0.945, 0.930],
      intensity: [0.00000, 0.00008, 0.00020, 0.00010, 0.00002, 0.00005, 0.00000, 0.00000]
    }
  },
  fs: {
    base: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.921, 0.924, 0.926, 0.922, 0.925, 0.923, 0.927, 0.924],
      intensity: [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    },
    ra: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.958, 0.940, 0.925, 0.948, 0.965, 0.950, 0.968, 0.9565],
      intensity: [1.6, 2.0, 2.5, 2.0, 1.6, 1.8, 1.6, 1.6]
    }
  },
  none: {
    base: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.934, 0.934, 0.934, 0.934, 0.934, 0.934, 0.934, 0.934],
      intensity: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    },
    ra: {
      labels: ["B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"],
      recall: [0.934, 0.934, 0.934, 0.934, 0.934, 0.934, 0.934, 0.934],
      intensity: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }
  }
};

let useLiveBenchmark = false;

const STATIC_BENCHMARK_SUMMARY = [
  {"defense": "AFP", "base_prec": "99.93%", "base_f1": "88.94%", "base_recall": "80.23%", "ra_prec": "99.57%", "ra_f1": "96.25%", "ra_recall": "93.19%", "delta_prec": "-0.36 pp", "delta_f1": "+7.31 pp", "delta_recall": "+12.97 pp"},
  {"defense": "RS", "base_prec": "99.95%", "base_f1": "89.16%", "base_recall": "80.57%", "ra_prec": "99.59%", "ra_f1": "96.27%", "ra_recall": "93.21%", "delta_prec": "-0.36 pp", "delta_f1": "+7.11 pp", "delta_recall": "+12.64 pp"},
  {"defense": "FS", "base_prec": "99.86%", "base_f1": "96.11%", "base_recall": "92.68%", "ra_prec": "99.73%", "ra_f1": "96.47%", "ra_recall": "93.45%", "delta_prec": "-0.13 pp", "delta_f1": "+0.36 pp", "delta_recall": "+0.77 pp"},
];

const STATIC_C1_C7_MATRIX = [
  {"defense": "afp", "mode": "C1", "precision_str": "99.57%", "f1_str": "96.25%", "recall_str": "93.19%", "research_config": "growth_factor=1.05"},
  {"defense": "afp", "mode": "C2", "precision_str": "99.58%", "f1_str": "96.24%", "recall_str": "93.17%", "research_config": "window=3"},
  {"defense": "afp", "mode": "C3", "precision_str": "99.55%", "f1_str": "96.25%", "recall_str": "93.20%", "research_config": "window=20"},
  {"defense": "afp", "mode": "C4", "precision_str": "99.84%", "f1_str": "94.66%", "recall_str": "90.07%", "research_config": "Rmin=0.90"},
  {"defense": "afp", "mode": "C5", "precision_str": "99.44%", "f1_str": "96.29%", "recall_str": "93.39%", "research_config": "Rmin=0.97"},
  {"defense": "afp", "mode": "C6", "precision_str": "99.74%", "f1_str": "95.99%", "recall_str": "92.56%", "research_config": "growth_factor=1.02"},
  {"defense": "afp", "mode": "C7", "precision_str": "99.45%", "f1_str": "96.31%", "recall_str": "93.40%", "research_config": "growth_factor=1.10"},
  {"defense": "rs", "mode": "C1", "precision_str": "99.59%", "f1_str": "96.27%", "recall_str": "93.21%", "research_config": "growth_factor=1.05"},
  {"defense": "rs", "mode": "C2", "precision_str": "99.60%", "f1_str": "96.28%", "recall_str": "93.23%", "research_config": "window=3"},
  {"defense": "rs", "mode": "C3", "precision_str": "99.55%", "f1_str": "96.26%", "recall_str": "93.23%", "research_config": "window=20"},
  {"defense": "rs", "mode": "C4", "precision_str": "99.85%", "f1_str": "94.70%", "recall_str": "90.12%", "research_config": "Rmin=0.90"},
  {"defense": "rs", "mode": "C5", "precision_str": "99.44%", "f1_str": "96.30%", "recall_str": "93.40%", "research_config": "Rmin=0.97"},
  {"defense": "rs", "mode": "C6", "precision_str": "99.75%", "f1_str": "96.02%", "recall_str": "92.61%", "research_config": "growth_factor=1.02"},
  {"defense": "rs", "mode": "C7", "precision_str": "99.46%", "f1_str": "96.32%", "recall_str": "93.43%", "research_config": "growth_factor=1.10"},
  {"defense": "fs", "mode": "C1", "precision_str": "99.73%", "f1_str": "96.47%", "recall_str": "93.45%", "research_config": "growth_factor=1.05"},
  {"defense": "fs", "mode": "C2", "precision_str": "99.71%", "f1_str": "96.47%", "recall_str": "93.47%", "research_config": "window=3"},
  {"defense": "fs", "mode": "C3", "precision_str": "99.74%", "f1_str": "96.46%", "recall_str": "93.43%", "research_config": "window=20"},
  {"defense": "fs", "mode": "C4", "precision_str": "99.85%", "f1_str": "96.13%", "recall_str": "92.72%", "research_config": "Rmin=0.90"},
  {"defense": "fs", "mode": "C5", "precision_str": "99.71%", "f1_str": "96.48%", "recall_str": "93.48%", "research_config": "Rmin=0.97"},
  {"defense": "fs", "mode": "C6", "precision_str": "99.73%", "f1_str": "96.47%", "recall_str": "93.46%", "research_config": "growth_factor=1.02"},
  {"defense": "fs", "mode": "C7", "precision_str": "99.70%", "f1_str": "96.46%", "recall_str": "93.46%", "research_config": "growth_factor=1.10"},
];

async function toggleLiveBenchmark() {
  const btns = document.querySelectorAll(".btn-toggle-benchmark");
  btns.forEach(btn => { btn.disabled = true; });
  const action = useLiveBenchmark ? "stop" : "start";

  try {
    if (action === "start") {
      // Prepare the dashboard before the first live flow is submitted.
      const modeResponse = await fetch("/api/dashboard/set-mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "recall-aware" })
      });
      if (!modeResponse.ok) throw new Error("Could not switch the dashboard to Recall-Aware mode.");
      const resetResponse = await fetch("/api/dashboard/reset", { method: "POST" });
      if (!resetResponse.ok) throw new Error("Could not reset the live benchmark counters.");

      baseFeedEvents = [];
      raFeedEvents = [];
      renderFeedTable("base", baseFeedEvents);
      renderFeedTable("ra", raFeedEvents);
      beginLiveBenchmarkBatchLog();
    }

    const controlResponse = await fetch("/api/attacker/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action })
    });
    const controlResult = await controlResponse.json();
    if (!controlResponse.ok) {
      throw new Error(controlResult.detail || controlResult.message || "Attacker stream control failed.");
    }

    useLiveBenchmark = action === "start";
    liveBenchmarkCollecting = useLiveBenchmark;
    setLiveBatchLogStatus(
      useLiveBenchmark ? "LIVE" : "LAST RUN",
      useLiveBenchmark
        ? "Streaming live results; the current partial batch updates as scored flows arrive."
        : "Stream stopped. The last live run remains available until the next run."
    );
    renderLiveBenchmarkTakeaways();
    btns.forEach(btn => {
      btn.textContent = useLiveBenchmark ? "Stop Live Benchmark" : "Compute Live Benchmark";
      btn.className = useLiveBenchmark ? "btn-action btn-toggle-benchmark" : "btn-subtle btn-toggle-benchmark";
    });

    if (useLiveBenchmark) {
      await fetchResults();
    } else {
      // Clear live feeds
      baseFeedEvents = [];
      raFeedEvents = [];
      renderFeedTable("base", baseFeedEvents);
      renderFeedTable("ra", raFeedEvents);

      if (latestResultsData) {
        renderAll(latestResultsData);
      }
    }
  } catch (error) {
    if (action === "start") {
      liveBenchmarkCollecting = false;
      liveBenchmarkRunStarted = false;
      useLiveBenchmark = false;
      setLiveBatchLogStatus("READY", "Click Compute Live Benchmark to populate this live run log.");
      renderLiveBenchmarkTakeaways();
    }
    console.error("Live benchmark control failed:", error);
    window.alert(error.message);
  } finally {
    btns.forEach(btn => { btn.disabled = false; });
  }
}

// Seed sample flows for feeds when table is empty
const SAMPLE_BASE_FEEDS = [];

const SAMPLE_RA_FEEDS = [];

document.addEventListener("DOMContentLoaded", () => {
  initCharts();
  initSensitivityEvidenceTableSort();
  setupSensitivityEvidenceCharts();
  initAppendixBatchLogExplorer();
  initB2ExperimentRunner();
  fetchInitialFeeds();
  fetchResults();
  initWebSocket();
});

function initB2ExperimentRunner() {
  const startButton = document.getElementById("b2-experiment-start");
  const cancelButton = document.getElementById("b2-experiment-cancel");
  if (!startButton || !cancelButton) return;

  startButton.addEventListener("click", startB2Experiment);
  cancelButton.addEventListener("click", cancelB2Experiment);
  document.getElementById("b2-results-visualize")
    ?.addEventListener("click", loadB2ResultsForVisualization);
  ["b2-results-attack", "b2-results-defense", "b2-results-metric"].forEach(id => {
    document.getElementById(id)?.addEventListener("change", renderB2ResultsChart);
  });
  refreshB2ExperimentStatus();
}

async function startB2Experiment() {
  const confirmed = window.confirm(
    "Run the full B2 matrix? This evaluates 18,144,000 samples across 252 runs and may take a long time. It does not start or stop the live attacker stream."
  );
  if (!confirmed) return;

  setB2ExperimentError("");
  resetB2ResultsVisualization();
  const startButton = document.getElementById("b2-experiment-start");
  if (startButton) startButton.disabled = true;
  try {
    const response = await fetch("/api/research/b2/start", { method: "POST" });
    const status = await readB2ExperimentResponse(response);
    renderB2ExperimentStatus(status);
    scheduleB2ExperimentPoll();
  } catch (error) {
    setB2ExperimentError(error.message);
    if (startButton) startButton.disabled = false;
  }
}

async function cancelB2Experiment() {
  const cancelButton = document.getElementById("b2-experiment-cancel");
  if (cancelButton) cancelButton.disabled = true;
  try {
    const response = await fetch("/api/research/b2/cancel", { method: "POST" });
    const status = await readB2ExperimentResponse(response);
    renderB2ExperimentStatus(status);
    scheduleB2ExperimentPoll();
  } catch (error) {
    setB2ExperimentError(error.message);
    if (cancelButton) cancelButton.disabled = false;
  }
}

async function refreshB2ExperimentStatus() {
  try {
    const response = await fetch("/api/research/b2/status");
    renderB2ExperimentStatus(await readB2ExperimentResponse(response));
  } catch (error) {
    setB2ExperimentError(error.message);
  }
}

async function readB2ExperimentResponse(response) {
  let payload = {};
  try {
    payload = await response.json();
  } catch (error) {
    throw new Error("The research runner returned an unreadable response.");
  }
  if (!response.ok) {
    throw new Error(payload.detail || payload.message || "Could not communicate with the research runner.");
  }
  return payload;
}

function renderB2ExperimentStatus(status) {
  const startButton = document.getElementById("b2-experiment-start");
  const cancelButton = document.getElementById("b2-experiment-cancel");
  const downloadLink = document.getElementById("b2-experiment-download");
  const visualizeButton = document.getElementById("b2-results-visualize");
  const progress = document.getElementById("b2-experiment-progress");
  const statusText = document.getElementById("b2-experiment-status");
  if (!startButton || !cancelButton || !downloadLink || !visualizeButton || !progress || !statusText) return;

  const active = ["starting", "running", "cancelling"].includes(status.state);
  const downloadReady = status.download_ready === true;
  const completedBatches = Number(status.completed_batches || 0);
  const totalBatches = Number(status.total_batches || 0);
  const percentage = totalBatches ? (completedBatches / totalBatches) * 100 : 0;
  progress.value = Number.isFinite(percentage) ? percentage : 0;
  startButton.disabled = active;
  startButton.textContent = status.state === "completed" ? "Run Again" : "Run Full Experiment";
  cancelButton.hidden = !["starting", "running", "cancelling"].includes(status.state);
  cancelButton.disabled = status.state === "cancelling";
  cancelButton.textContent = status.state === "cancelling" ? "Cancelling…" : "Cancel Run";
  downloadLink.hidden = !downloadReady;
  visualizeButton.hidden = !downloadReady;

  const runText = status.total_runs
    ? `Run ${Number(status.run_number || 0).toLocaleString()} of ${Number(status.total_runs).toLocaleString()}`
    : "";
  const batchText = status.total_batches
    ? ` · Batch ${Number(status.batch_id || 0).toLocaleString()} · ${completedBatches.toLocaleString()} of ${totalBatches.toLocaleString()} total batches`
    : "";
  const attackText = status.attack_total
    ? ` · Attack preparation ${Number(status.attack_completed || 0).toLocaleString()} of ${Number(status.attack_total).toLocaleString()}`
    : "";
  statusText.textContent = `${status.phase || status.state || "Idle"}${runText ? ` · ${runText}` : ""}${batchText}${attackText}`;

  if (status.state === "failed") {
    setB2ExperimentError(status.error || "The B2 experiment failed.");
  } else if (status.state === "cancelled") {
    setB2ExperimentError("Run cancelled. Its partial output is not presented as a completed CSV.");
  } else if (status.state === "completed") {
    setB2ExperimentError("");
  }
  if (active) scheduleB2ExperimentPoll();
  else clearB2ExperimentPoll();
}

function setB2ExperimentError(message) {
  const errorElement = document.getElementById("b2-experiment-error");
  if (!errorElement) return;
  errorElement.textContent = message;
  errorElement.hidden = !message;
}

async function loadB2ResultsForVisualization() {
  const button = document.getElementById("b2-results-visualize");
  const explorer = document.getElementById("b2-results-explorer");
  if (!button || !explorer) return;

  button.disabled = true;
  button.textContent = "Loading results…";
  setB2ResultsError("");
  try {
    const response = await fetch("/api/research/b2/download");
    const csvText = await response.text();
    if (!response.ok) {
      let message = `Could not load the completed CSV (${response.status}).`;
      try {
        const payload = JSON.parse(csvText);
        message = payload.detail || payload.message || message;
      } catch {
        if (csvText) message = csvText;
      }
      throw new Error(message);
    }

    b2ResultRows = parseB2ExperimentCsv(csvText);
    populateB2ResultsFilters();
    explorer.hidden = false;
    renderB2ResultsChart();
    button.textContent = "Refresh visualization";
  } catch (error) {
    setB2ResultsError(error.message || String(error));
  } finally {
    button.disabled = false;
    if (!b2ResultRows) button.textContent = "Visualize completed CSV";
  }
}

function parseB2ExperimentCsv(csvText) {
  const records = parseCsvRecords(csvText);
  if (!records.length) throw new Error("The generated CSV is empty.");

  const headers = records.shift();
  headers[0] = headers[0].replace(/^\uFEFF/, "");
  const indexes = new Map(headers.map((header, index) => [header, index]));
  const required = [
    "Controller Configuration ID",
    "Defense Mechanism",
    "Attack Scenario",
    "Seed",
    "Batch ID",
    "Perturbation Intensity",
    "Precision (%)",
    "Recall (%)",
    "F1-Score (%)"
  ];
  const missing = required.filter(header => !indexes.has(header));
  if (missing.length) {
    throw new Error(`The generated CSV is missing columns: ${missing.join(", ")}.`);
  }

  const rows = [];
  records.forEach((record, rowIndex) => {
    if (record.length !== headers.length) {
      throw new Error(`CSV row ${rowIndex + 2} has an unexpected number of columns.`);
    }
    const row = {
      config: record[indexes.get("Controller Configuration ID")],
      defense: record[indexes.get("Defense Mechanism")],
      attack: record[indexes.get("Attack Scenario")],
      seed: parseB2CsvNumber(record, indexes, "Seed", rowIndex),
      batch: parseB2CsvNumber(record, indexes, "Batch ID", rowIndex),
      intensity: parseB2CsvNumber(record, indexes, "Perturbation Intensity", rowIndex),
      "Precision (%)": parseB2CsvNumber(record, indexes, "Precision (%)", rowIndex),
      "Recall (%)": parseB2CsvNumber(record, indexes, "Recall (%)", rowIndex),
      "F1-Score (%)": parseB2CsvNumber(record, indexes, "F1-Score (%)", rowIndex)
    };
    if (!row.config || !row.defense || !row.attack) {
      throw new Error(`CSV row ${rowIndex + 2} is missing a run label.`);
    }
    rows.push(row);
  });
  if (!rows.length) throw new Error("The generated CSV contains no result rows.");
  return rows;
}

function parseB2CsvNumber(record, indexes, column, rowIndex) {
  const value = Number(record[indexes.get(column)]);
  if (!Number.isFinite(value)) {
    throw new Error(`CSV row ${rowIndex + 2} has an invalid value for ${column}.`);
  }
  return value;
}

function parseCsvRecords(csvText) {
  const records = [];
  let record = [];
  let field = "";
  let inQuotes = false;

  const finishRecord = () => {
    record.push(field);
    if (record.some(value => value.trim() !== "")) records.push(record);
    record = [];
    field = "";
  };

  for (let index = 0; index < csvText.length; index += 1) {
    const character = csvText[index];
    if (inQuotes) {
      if (character === '"' && csvText[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (character === '"') {
        inQuotes = false;
      } else {
        field += character;
      }
    } else if (character === '"' && field.length === 0) {
      inQuotes = true;
    } else if (character === ",") {
      record.push(field);
      field = "";
    } else if (character === "\n" || character === "\r") {
      finishRecord();
      if (character === "\r" && csvText[index + 1] === "\n") index += 1;
    } else {
      field += character;
    }
  }

  if (inQuotes) throw new Error("The generated CSV has an unterminated quoted field.");
  if (field.length || record.length) finishRecord();
  return records;
}

function populateB2ResultsFilters() {
  const attackSelect = document.getElementById("b2-results-attack");
  const defenseSelect = document.getElementById("b2-results-defense");
  if (!attackSelect || !defenseSelect || !b2ResultRows) return;

  const attacks = [...new Set(b2ResultRows.map(row => row.attack))].sort();
  const defenses = [...new Set(b2ResultRows.map(row => row.defense))].sort();
  setB2ResultsSelectOptions(attackSelect, attacks);
  setB2ResultsSelectOptions(defenseSelect, defenses);
}

function setB2ResultsSelectOptions(select, values) {
  const previous = select.value;
  select.replaceChildren();
  values.forEach(value => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
  if (values.includes(previous)) select.value = previous;
}

function renderB2ResultsChart() {
  if (!b2ResultRows) return;
  const canvas = document.getElementById("b2-results-chart");
  const attack = document.getElementById("b2-results-attack")?.value;
  const defense = document.getElementById("b2-results-defense")?.value;
  const metric = document.getElementById("b2-results-metric")?.value;
  const summary = document.getElementById("b2-results-summary");
  if (!canvas || !attack || !defense || !metric || !summary) return;

  const rows = b2ResultRows.filter(row => row.attack === attack && row.defense === defense);
  const batches = [...new Set(rows.map(row => row.batch))].sort((a, b) => a - b);
  const aggregateByConfigBatch = new Map();
  const seedsByConfig = new Map();
  rows.forEach(row => {
    const key = `${row.config}\u0000${row.batch}`;
    const aggregate = aggregateByConfigBatch.get(key) || { sum: 0, count: 0 };
    aggregate.sum += metric === "Perturbation Intensity" ? row.intensity : row[metric];
    aggregate.count += 1;
    aggregateByConfigBatch.set(key, aggregate);
    if (!seedsByConfig.has(row.config)) seedsByConfig.set(row.config, new Set());
    seedsByConfig.get(row.config).add(row.seed);
  });

  const configOrder = ["Base", "C1", "C2", "C3", "C4", "C5", "C6", "C7"];
  const configs = configOrder.filter(config => seedsByConfig.has(config));
  const colors = [
    "#94a3b8", "#3b82f6", "#14b8a6", "#f59e0b",
    "#a78bfa", "#f472b6", "#22c55e", "#fb7185"
  ];
  const datasets = configs.map((config, index) => ({
    label: `${config} (mean of ${seedsByConfig.get(config).size} seeds)`,
    data: batches.map(batch => {
      const aggregate = aggregateByConfigBatch.get(`${config}\u0000${batch}`);
      return aggregate ? aggregate.sum / aggregate.count : null;
    }),
    borderColor: colors[index % colors.length],
    backgroundColor: colors[index % colors.length],
    borderWidth: 2,
    pointRadius: 0,
    tension: 0.15,
    spanGaps: false
  }));

  summary.textContent = rows.length
    ? `Showing ${batches.length} source batches; each point averages the available seeds for that configuration (500 samples per batch).`
    : "No results match the selected attack and defense.";

  if (b2ResultsChart) {
    b2ResultsChart.destroy();
    b2ResultsChart = null;
  }
  if (!datasets.length) return;

  const isIntensity = metric === "Perturbation Intensity";
  b2ResultsChart = new Chart(canvas, {
    type: "line",
    data: { labels: batches, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "bottom", labels: { color: "#94a3b8" } },
        tooltip: {
          callbacks: {
            title: items => `Source batch ${items[0].label}`,
            label: context => {
              const value = Number(context.parsed.y);
              return `${context.dataset.label}: ${isIntensity ? value.toPrecision(3) : `${value.toFixed(2)}%`}`;
            }
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Source batch ID", color: "#94a3b8" },
          ticks: { color: "#64748b" },
          grid: { color: "rgba(148, 163, 184, 0.12)" }
        },
        y: {
          beginAtZero: true,
          min: isIntensity ? undefined : 0,
          max: isIntensity ? undefined : 100,
          title: { display: true, text: metric, color: "#94a3b8" },
          ticks: {
            color: "#64748b",
            callback: value => isIntensity
              ? Number(value).toPrecision(3)
              : `${Number(value).toFixed(0)}%`
          },
          grid: { color: "rgba(148, 163, 184, 0.12)" }
        }
      }
    }
  });
}

function setB2ResultsError(message) {
  const errorElement = document.getElementById("b2-results-error");
  if (!errorElement) return;
  errorElement.textContent = message;
  errorElement.hidden = !message;
}

function resetB2ResultsVisualization() {
  b2ResultRows = null;
  if (b2ResultsChart) {
    b2ResultsChart.destroy();
    b2ResultsChart = null;
  }
  const explorer = document.getElementById("b2-results-explorer");
  if (explorer) explorer.hidden = true;
  const button = document.getElementById("b2-results-visualize");
  if (button) button.textContent = "Visualize completed CSV";
  setB2ResultsError("");
}

function scheduleB2ExperimentPoll() {
  clearB2ExperimentPoll();
  b2ExperimentPollTimer = window.setTimeout(async () => {
    await refreshB2ExperimentStatus();
  }, 2000);
}

function clearB2ExperimentPoll() {
  if (b2ExperimentPollTimer !== null) {
    window.clearTimeout(b2ExperimentPollTimer);
    b2ExperimentPollTimer = null;
  }
}

window.addEventListener("themeChanged", () => {
  updateChartTheme();
});

// -----------------------------------------------------------------------------
// Defense Selection
// -----------------------------------------------------------------------------
async function handleSelectDefense(defCode) {
  currentSelectedDefense = (defCode || "afp").toLowerCase();

  ["afp", "rs", "fs", "none"].forEach(code => {
    const btn = document.getElementById(`btn-def-${code}`);
    if (btn) {
      if (code === currentSelectedDefense) {
        btn.classList.add("active");
      } else {
        btn.classList.remove("active");
      }
    }
  });

  try {
    await fetch("/api/dashboard/set-defense", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ defense: currentSelectedDefense })
    });
  } catch (err) {
    console.warn("Failed to set defense on server:", err);
  }

  if (!useLiveBenchmark && latestResultsData) {
    renderAll(latestResultsData);
  } else {
    updateComparisonColumns();
    pollEvaluationResults();
  }
}

// -----------------------------------------------------------------------------
// REST & WebSocket Communication
// -----------------------------------------------------------------------------
async function fetchResults() {
  try {
    const res = await fetch("/api/results");
    if (res.ok) {
      const data = await res.json();
      latestResultsData = data;
      if (data.active_defense) {
        currentSelectedDefense = data.active_defense.toLowerCase();
        // sync button state
        ["afp", "rs", "fs", "none"].forEach(code => {
          const btn = document.getElementById(`btn-def-${code}`);
          if (btn) {
            btn.classList.toggle("active", code === currentSelectedDefense);
          }
        });
      }
      renderAll(data);
    }
  } catch (err) {
    console.warn("Failed to fetch initial results:", err);
  }
}

async function fetchInitialFeeds() {
  try {
    const resBase = await fetch("/api/history?controller_mode=Base&limit=8");
    if (resBase.ok) {
      const json = await resBase.json();
      if (json.data && json.data.length > 0) {
        baseFeedEvents = json.data.map(formatFeedItem);
      } else {
        baseFeedEvents = [...SAMPLE_BASE_FEEDS];
      }
    } else {
      baseFeedEvents = [...SAMPLE_BASE_FEEDS];
    }
  } catch (e) {
    baseFeedEvents = [...SAMPLE_BASE_FEEDS];
  }

  try {
    const resRA = await fetch("/api/history?controller_mode=Recall-Aware&limit=8");
    if (resRA.ok) {
      const json = await resRA.json();
      if (json.data && json.data.length > 0) {
        raFeedEvents = json.data.map(formatFeedItem);
      } else {
        raFeedEvents = [...SAMPLE_RA_FEEDS];
      }
    } else {
      raFeedEvents = [...SAMPLE_RA_FEEDS];
    }
  } catch (e) {
    raFeedEvents = [...SAMPLE_RA_FEEDS];
  }

  renderFeedTable("base", baseFeedEvents);
  renderFeedTable("ra", raFeedEvents);
}

function formatFeedItem(item) {
  if (!item) return null;
  const t = item.timestamp
    ? (item.timestamp.includes("T") ? item.timestamp.split("T")[1]?.slice(0, 8) : item.timestamp)
    : (item.timestamp_utc
      ? (item.timestamp_utc.includes("T") ? item.timestamp_utc.split("T")[1]?.slice(0, 8) : item.timestamp_utc)
      : (item.time || "Just Now"));
  const isBlocked = (item.action && item.action.includes("403")) || item.status === "Attack";
  const actionText = isBlocked ? "403 Blocked" : "200 Allowed";
  const confText = item.confidence != null
    ? `${(item.confidence * 100).toFixed(1)}%`
    : (item.conf || (item.predicted_class_confidence ? `${(item.predicted_class_confidence * 100).toFixed(1)}%` : "98.5%"));
  return {
    time: t,
    ip: item.source_ip || item.ip || "10.0.0.1",
    family: item.traffic_family || item.type || item.family || (item.role === "Query" ? "Adversarial Probe" : (item.ground_truth_status?.includes("1") ? "Malicious Flow" : "Benign Flow")),
    action: actionText,
    conf: confText
  };
}

function initWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws`;
  let ws;

  function connect() {
    ws = new WebSocket(wsUrl);

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);

        // Update Matrix, Summary, and Takeaways
        if (msg.payload) {
          if (msg.payload.history) {
            seedChartHistory(msg.payload);
          }
          if (msg.payload.evaluation_results) {
            latestResultsData = msg.payload.evaluation_results;
            renderAll(latestResultsData);
          }

          // Initial state recent feeds if available
          if (msg.event_type === "initial_state") {
            if (msg.payload.recent_base_feed && msg.payload.recent_base_feed.length > 0) {
              baseFeedEvents = msg.payload.recent_base_feed.map(formatFeedItem);
              renderFeedTable("base", baseFeedEvents);
            }
            if (msg.payload.recent_ra_feed && msg.payload.recent_ra_feed.length > 0) {
              raFeedEvents = msg.payload.recent_ra_feed.map(formatFeedItem);
              renderFeedTable("ra", raFeedEvents);
            }
          }
        }

        // Live Feed Updates: Both Base and Recall-Aware respond concurrently to network traffic
        if (msg.base_entry) {
          const bEntry = formatFeedItem(msg.base_entry);
          baseFeedEvents.unshift(bEntry);
          if (baseFeedEvents.length > 12) baseFeedEvents.pop();
          renderFeedTable("base", baseFeedEvents);
        }

        if (msg.ra_entry) {
          const rEntry = formatFeedItem(msg.ra_entry);
          raFeedEvents.unshift(rEntry);
          if (raFeedEvents.length > 12) raFeedEvents.pop();
          renderFeedTable("ra", raFeedEvents);
          recordLiveBenchmarkFlow(msg.ra_entry);
        }

        // Single entry fallback
        if (!msg.base_entry && !msg.ra_entry && msg.entry) {
          const entry = formatFeedItem(msg.entry);
          if (msg.entry.mode === "Base") {
            baseFeedEvents.unshift(entry);
            if (baseFeedEvents.length > 12) baseFeedEvents.pop();
            renderFeedTable("base", baseFeedEvents);
          } else {
            raFeedEvents.unshift(entry);
            if (raFeedEvents.length > 12) raFeedEvents.pop();
            renderFeedTable("ra", raFeedEvents);
          }
        }
      } catch (e) {
        console.error("WS parse error:", e);
      }
    };

    ws.onclose = () => setTimeout(connect, 3000);
    ws.onerror = () => ws.close();
  }

  connect();
}

// -----------------------------------------------------------------------------
// Render Orchestration
// -----------------------------------------------------------------------------
function renderAll(data) {
  if (!data) return;

  // Header quick info
  const defEl = document.getElementById("lbl-active-defense");
  if (defEl) defEl.textContent = (data.active_defense || "AFP").toUpperCase();


  const trafficEl = document.getElementById("lbl-session-traffic");
  if (trafficEl) trafficEl.textContent = Number(data.total_traffic || 0).toLocaleString();

  // Render Section 1: Side-by-side columns
  updateComparisonColumns();

  // Render Section 2: Full Matrix
  renderMatrixTable(data);

  // Render Section 3: Summary
  renderSummaryTable(data.summary || []);
  renderConfigSummaryTable(data.matrix || []);
  renderSensitivityEvidenceTable();

  // Render Section 4: Takeaways
  renderTakeaways(data.takeaways || []);
  
  const panel = document.getElementById("static-research-charts-panel");
  if (panel) {
    if (!useLiveBenchmark) {
      panel.style.display = "block";
      renderResearchCharts();
    } else {
      panel.style.display = "none";
    }
  }
}

function updateComparisonColumns() {
  const defKey = currentSelectedDefense;
  const defUpper = defKey.toUpperCase();
  
  let matrixToUse = [];
  let summaryToUse = [];
  
  if (!useLiveBenchmark) {
    matrixToUse = STATIC_C1_C7_MATRIX;
    summaryToUse = STATIC_BENCHMARK_SUMMARY;
  } else {
    matrixToUse = (latestResultsData && latestResultsData.matrix) ? latestResultsData.matrix : [];
    summaryToUse = (latestResultsData && latestResultsData.summary) ? latestResultsData.summary : [];
  }

  const summaryItem = summaryToUse.find(s => s.defense.toLowerCase() === defKey) || {
    evasions_prevented: "-", controller_state: "N/A"
  };

  let fallbackInt = "0.00030";
  if (defKey === "rs") fallbackInt = "0.00020";
  if (defKey === "fs") fallbackInt = "2.0";

  // Find Base arm and Recall-Aware arm for the selected defense
  let baseArm = matrixToUse.find(m => m.defense.toLowerCase() === defKey && m.mode.toLowerCase() === "base") || {
    recall_str: useLiveBenchmark ? "100.00%" : (summaryItem.base_recall || "100.00%"), 
    precision_str: useLiveBenchmark ? "100.00%" : (summaryItem.base_prec || "100.00%"), 
    f1_str: useLiveBenchmark ? "100.00%" : (summaryItem.base_f1 || "100.00%"),
    intensity: useLiveBenchmark ? "-" : fallbackInt, tp: 0, fn: 0
  };
  
  if (useLiveBenchmark && baseArm && (baseArm.evaluated_flows === 0 || (!baseArm.tp && !baseArm.fn && !baseArm.fp))) {
    baseArm.recall_str = "100.00%";
    baseArm.precision_str = "100.00%";
    baseArm.f1_str = "100.00%";
  }

  const raModeToSearch = useLiveBenchmark ? "recall-aware" : "c1";
  let raArm = matrixToUse.find(m => m.defense.toLowerCase() === defKey && m.mode.toLowerCase() === raModeToSearch) || {
    recall_str: useLiveBenchmark ? "100.00%" : "100.00%", 
    precision_str: useLiveBenchmark ? "100.00%" : "100.00%", 
    f1_str: useLiveBenchmark ? "100.00%" : "100.00%", 
    intensity: "-", state: "-", tp: 0, fn: 0
  };

  if (useLiveBenchmark && raArm && (raArm.evaluated_flows === 0 || (!raArm.tp && !raArm.fn && !raArm.fp))) {
    raArm.recall_str = "100.00%";
    raArm.precision_str = "100.00%";
    raArm.f1_str = "100.00%";
  }

  // Base Column DOM elements
  const baseDefInd = document.getElementById("base-defense-indicator");
  if (baseDefInd) baseDefInd.textContent = `Defense: ${defUpper}`;

  const baseIntEl = document.getElementById("base-intensity-display");
  if (baseIntEl) baseIntEl.textContent = baseArm.intensity || "0.00030";

  const baseFlows = baseArm.evaluated_flows != null ? baseArm.evaluated_flows : ((baseArm.tp || 0) + (baseArm.fn || 0) + (baseArm.fp || 0) + (baseArm.tn || 0));
  const baseFlowsEl = document.getElementById("base-flows-display");
  if (baseFlowsEl) baseFlowsEl.textContent = Number(baseFlows).toLocaleString();

  const basePEl = document.getElementById("base-p-val");
  if (basePEl) basePEl.textContent = baseArm.precision_str || "100.0%";

  const baseREl = document.getElementById("base-r-val");
  if (baseREl) baseREl.textContent = baseArm.recall_str || "77.8%";

  const baseF1El = document.getElementById("base-f1-val");
  if (baseF1El) baseF1El.textContent = baseArm.f1_str || "87.5%";

  // Recall-Aware Column DOM elements
  const raDefInd = document.getElementById("ra-defense-indicator");
  if (raDefInd) raDefInd.textContent = `Defense: ${defUpper}`;

  const raIntEl = document.getElementById("ra-intensity-display");
  if (raIntEl) raIntEl.textContent = raArm.intensity || "0.00003";

  const raEvEl = document.getElementById("ra-evasions-display");
  if (raEvEl) raEvEl.textContent = summaryItem.evasions_prevented || "+2,900";

  const raFlows = raArm.evaluated_flows != null ? raArm.evaluated_flows : ((raArm.tp || 0) + (raArm.fn || 0) + (raArm.fp || 0) + (raArm.tn || 0));
  const raFlowsEl = document.getElementById("ra-flows-display");
  if (raFlowsEl) raFlowsEl.textContent = Number(raFlows).toLocaleString();

  const raStatePill = document.getElementById("ra-state-pill");
  if (raStatePill) {
    const rawUpper = (summaryItem.controller_state || raArm.state || "STABLE").toUpperCase();
    let text = "STABLE";
    let colorClass = "green";
    if (rawUpper.includes("ACTIVE") || rawUpper.includes("YELLOW")) {
      text = "ACTIVE";
      colorClass = "yellow";
    } else if (rawUpper.includes("RECOVERY") || rawUpper.includes("RED")) {
      text = "RECOVERY";
      colorClass = "red";
    } else if (rawUpper.includes("BYPASS")) {
      text = "BYPASSED";
      colorClass = "bypassed";
    }
    raStatePill.textContent = summaryItem.controller_state || text;
    raStatePill.className = `ra-status-badge ${colorClass} ${text.toLowerCase()}`;
  }

  const raPEl = document.getElementById("ra-p-val");
  if (raPEl) raPEl.textContent = raArm.precision_str || "100.0%";

  const raREl = document.getElementById("ra-r-val");
  if (raREl) raREl.textContent = raArm.recall_str || "89.4%";

  const raF1El = document.getElementById("ra-f1-val");
  if (raF1El) raF1El.textContent = raArm.f1_str || "94.4%";

  // Update Chart Lines for selected defense
  updateChartsForDefense(defKey);
}

function renderFeedTable(type, events) {
  const tbody = document.getElementById(`${type}-feed-tbody`);
  if (!tbody) return;

  if (!useLiveBenchmark || !events || events.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center; color:var(--text-muted); padding:14px;">No flows recorded yet.</td></tr>`;
    return;
  }

  let html = "";
  events.slice(0, 8).forEach(ev => {
    const isBlocked = ev.action && ev.action.includes("403");
    const badgeStyle = isBlocked
      ? "background: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.25);"
      : "background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.25);";

    html += `
      <tr>
        <td style="font-family: var(--font-mono, monospace); color: var(--text-muted);">${escapeHtml(ev.time)}</td>
        <td style="font-family: var(--font-mono, monospace); font-weight: 600;">${escapeHtml(ev.ip)}</td>
        <td style="color: var(--text-secondary);">${escapeHtml(ev.family)}</td>
        <td>
          <span style="display:inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; ${badgeStyle}">
            ${escapeHtml(ev.action)}
          </span>
        </td>
        <td style="text-align: right; font-family: var(--font-mono, monospace); color: var(--text-secondary);">${escapeHtml(ev.conf)}</td>
      </tr>
    `;
  });

  tbody.innerHTML = html;
}

// -----------------------------------------------------------------------------
// Chart.js Setup & Synchronization
// -----------------------------------------------------------------------------
const chartHistory = {
  afp: createChartHistory(),
  rs: createChartHistory(),
  fs: createChartHistory(),
  none: createChartHistory()
};
const DEFAULT_CHART_WINDOW = 60;
const MIN_CHART_WINDOW = 5;
const chartView = {
  start: 0,
  end: -1,
  windowSize: DEFAULT_CHART_WINDOW,
  followLatest: true,
  fitAll: false
};
let activeChartHistoryKey = "afp";
let chartDrag = null;

function createChartHistory() {
  return { labels: [], recall: [], intensity: [], lastFlowCount: null, lastSampleKey: null, seeded: false };
}

function initCharts() {
  if (typeof Chart === "undefined") return;

  const ctxRA = document.getElementById("raChart");
  if (!ctxRA) return;

  raChart = new Chart(ctxRA, {
    type: "line",
    data: {
      datasets: [
        {
          label: "Recall",
          data: [],
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.08)",
          borderWidth: 2,
          tension: 0,
          pointRadius: 0,
          pointHoverRadius: 4,
          hitRadius: 6,
          yAxisID: "y"
        },
        {
          label: "Intensity",
          data: [],
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.08)",
          borderWidth: 2,
          tension: 0,
          pointRadius: 0,
          pointHoverRadius: 4,
          hitRadius: 6,
          yAxisID: "y1"
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      normalized: true,
      parsing: false,
      interaction: { intersect: false, mode: "index" },
      plugins: {
        legend: { display: false },
        decimation: { enabled: true, algorithm: "lttb", samples: 1000 },
        tooltip: {
          backgroundColor: "rgba(13, 22, 41, 0.95)",
          borderColor: "#1a2a47",
          borderWidth: 1,
          titleColor: "#f1f5f9",
          bodyColor: "#94a3b8",
          padding: 6,
          boxPadding: 4,
          usePointStyle: true,
          callbacks: {
            title(items) {
              const sample = Math.round(items[0]?.parsed?.x);
              return chartHistory[activeChartHistoryKey]?.labels[sample] || `Sample ${sample + 1}`;
            },
            label(context) {
              const value = context.parsed.y;
              return context.dataset.label === "Recall"
                ? `Recall: ${(value * 100).toFixed(2)}%`
                : `Intensity: ${Number(value).toPrecision(3)}`;
            }
          }
        }
      },
      scales: {
        x: {
          type: "linear",
          grid: { display: false },
          ticks: {
            color: "#64748b",
            font: { size: 9 },
            maxTicksLimit: 8,
            callback(value) {
              return chartHistory[activeChartHistoryKey]?.labels[Math.round(Number(value))] || "";
            }
          }
        },
        y: {
          type: "linear",
          position: "left",
          min: 0.60,
          max: 1.00,
          ticks: {
            stepSize: 0.10,
            color: "#64748b",
            font: { size: 9 },
            callback: value => (value * 100).toFixed(0) + "%"
          },
          grid: {
            color: "rgba(100, 116, 139, 0.15)",
            borderDash: [3, 3]
          }
        },
        y1: {
          type: "linear",
          position: "right",
          min: 0,
          grid: { drawOnChartArea: false },
          ticks: {
            color: "#64748b",
            font: { size: 8 },
            callback: value => Number(value).toPrecision(2)
          }
        }
      }
    }
  });

  initChartControls(ctxRA);
  updateChartsForDefense("afp");
}

function seedChartHistory(payload) {
  const results = payload?.evaluation_results;
  const key = (results?.active_defense || payload?.afp?.defense_name || currentSelectedDefense || "afp").toLowerCase();
  const hist = chartHistory[key];
  const serverHistory = payload?.history;
  if (!hist || hist.seeded || !Array.isArray(serverHistory?.labels)) return;

  const matrix = results?.matrix || [];
  const raArm = matrix.find(item =>
    item.defense?.toLowerCase() === key && item.mode?.toLowerCase() === "recall-aware"
  );
  const recallValues = serverHistory.recall || [];
  const intensityValues = serverHistory.afp_intensity || [];
  const pointCount = Math.min(serverHistory.labels.length, recallValues.length, intensityValues.length);
  const samples = [];

  for (let index = 0; index < pointCount; index++) {
    const recall = Number(recallValues[index]);
    const intensity = Number(intensityValues[index]);
    if (Number.isFinite(recall) && Number.isFinite(intensity)) {
      samples.push({
        label: String(serverHistory.labels[index]),
        recall,
        intensity
      });
    }
  }

  if (samples.length === 0) return;

  hist.labels = samples.map(sample => sample.label);
  hist.recall = samples.map(sample => sample.recall);
  hist.intensity = samples.map(sample => sample.intensity);
  const flowCount = raArm?.evaluated_flows != null ? Number(raArm.evaluated_flows) : null;
  hist.lastFlowCount = Number.isFinite(flowCount) ? flowCount : null;
  hist.lastSampleKey = `${samples[samples.length - 1].recall}:${samples[samples.length - 1].intensity}`;
  hist.seeded = true;
}

function initChartControls(canvas) {
  document.querySelectorAll("[data-chart-action]").forEach(button => {
    button.addEventListener("click", () => handleChartAction(button.dataset.chartAction));
  });

  canvas.addEventListener("wheel", event => {
    const hist = chartHistory[activeChartHistoryKey];
    if (!raChart?.chartArea || !hist?.labels.length) return;
    event.preventDefault();
    const bounds = canvas.getBoundingClientRect();
    const canvasX = (event.clientX - bounds.left) * (raChart.width / bounds.width);
    const relativeX = canvasX - raChart.chartArea.left;
    const anchor = Math.max(0, Math.min(1, relativeX / raChart.chartArea.width));
    zoomChart(event.deltaY < 0 ? 1 : -1, anchor);
  }, { passive: false });

  canvas.addEventListener("pointerdown", event => {
    const hist = chartHistory[activeChartHistoryKey];
    if (event.button !== 0 || !raChart?.chartArea || !hist?.labels.length) return;
    applyChartView(hist.labels.length, false);
    chartDrag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startIndex: chartView.start,
      windowSize: chartView.end - chartView.start + 1,
      plotWidth: raChart.chartArea.width * (canvas.clientWidth / raChart.width)
    };
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = "grabbing";
  });

  canvas.addEventListener("pointermove", event => {
    const hist = chartHistory[activeChartHistoryKey];
    if (!chartDrag || chartDrag.pointerId !== event.pointerId || !hist?.labels.length) return;
    const delta = Math.round((chartDrag.startX - event.clientX) / chartDrag.plotWidth * chartDrag.windowSize);
    chartView.windowSize = chartDrag.windowSize;
    chartView.start = Math.max(0, Math.min(
      hist.labels.length - chartDrag.windowSize,
      chartDrag.startIndex + delta
    ));
    chartView.fitAll = false;
    chartView.followLatest = chartView.start + chartDrag.windowSize >= hist.labels.length;
    applyChartView(hist.labels.length);
  });

  const endDrag = event => {
    if (!chartDrag || chartDrag.pointerId !== event.pointerId) return;
    chartDrag = null;
    canvas.style.cursor = "grab";
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
}

function handleChartAction(action) {
  const hist = chartHistory[activeChartHistoryKey];
  const total = hist?.labels.length || 0;
  if (!total) return;

  applyChartView(total, false);
  const windowSize = chartView.end - chartView.start + 1;

  if (action === "live") {
    if (chartView.fitAll) chartView.windowSize = Math.min(DEFAULT_CHART_WINDOW, total);
    chartView.followLatest = true;
    chartView.fitAll = false;
  } else if (action === "fit") {
    chartView.followLatest = true;
    chartView.fitAll = true;
    chartView.windowSize = total;
  } else if (action === "prev" || action === "next") {
    const shift = Math.max(1, Math.floor(windowSize * 0.75));
    chartView.start = action === "prev"
      ? Math.max(0, chartView.start - shift)
      : Math.min(total - windowSize, chartView.start + shift);
    chartView.windowSize = windowSize;
    chartView.fitAll = false;
    chartView.followLatest = chartView.start + windowSize >= total;
  } else if (action === "zoom-in") {
    zoomChart(1);
    return;
  } else if (action === "zoom-out") {
    zoomChart(-1);
    return;
  }

  applyChartView(total);
}

function zoomChart(direction, anchor = null) {
  const hist = chartHistory[activeChartHistoryKey];
  const total = hist?.labels.length || 0;
  if (!total) return;

  applyChartView(total, false);
  const oldStart = chartView.start;
  const oldSize = chartView.end - oldStart + 1;
  const newSize = direction > 0
    ? Math.max(MIN_CHART_WINDOW, Math.floor(oldSize / 1.5))
    : Math.min(total, Math.ceil(oldSize * 1.5));

  if (newSize === oldSize) return;
  if (newSize >= total) {
    chartView.start = 0;
    chartView.end = total - 1;
    chartView.windowSize = total;
    chartView.fitAll = true;
    chartView.followLatest = true;
  } else {
    const wasFollowing = chartView.followLatest;
    const anchorRatio = anchor == null ? (wasFollowing ? 1 : 0.5) : anchor;
    const anchorIndex = oldStart + (oldSize - 1) * anchorRatio;
    chartView.windowSize = newSize;
    chartView.start = Math.max(0, Math.min(
      total - newSize,
      Math.round(anchorIndex - (newSize - 1) * anchorRatio)
    ));
    chartView.end = chartView.start + newSize - 1;
    chartView.fitAll = false;
    chartView.followLatest = wasFollowing && chartView.end === total - 1;
  }

  applyChartView(total);
}

function applyChartView(total, redraw = true) {
  if (!raChart) return;

  if (total === 0) {
    chartView.start = 0;
    chartView.end = -1;
    delete raChart.options.scales.x.min;
    delete raChart.options.scales.x.max;
  } else if (chartView.fitAll) {
    chartView.start = 0;
    chartView.end = total - 1;
    chartView.windowSize = total;
  } else if (chartView.followLatest) {
    chartView.end = total - 1;
    chartView.start = Math.max(0, chartView.end - chartView.windowSize + 1);
  } else {
    chartView.start = Math.max(0, Math.min(total - 1, chartView.start));
    chartView.end = Math.min(total - 1, chartView.start + chartView.windowSize - 1);
    chartView.windowSize = chartView.end - chartView.start + 1;
  }

  if (total > 0) {
    raChart.options.scales.x.min = chartView.start;
    raChart.options.scales.x.max = chartView.end;
  }

  syncChartControls(total);
  if (redraw) raChart.update("none");
}

function syncChartControls(total) {
  const visibleCount = chartView.end >= chartView.start ? chartView.end - chartView.start + 1 : 0;
  const disabled = {
    prev: total === 0 || chartView.start === 0,
    "zoom-out": total === 0 || visibleCount >= total,
    "zoom-in": total === 0 || visibleCount <= MIN_CHART_WINDOW,
    next: total === 0 || chartView.end >= total - 1,
    fit: total === 0 || (visibleCount >= total && chartView.fitAll),
    live: total === 0 || chartView.followLatest
  };

  document.querySelectorAll("[data-chart-action]").forEach(button => {
    const action = button.dataset.chartAction;
    button.disabled = Boolean(disabled[action]);
    const isLive = action === "live" && chartView.followLatest;
    button.classList.toggle("is-active", isLive);
    if (action === "live") button.setAttribute("aria-pressed", String(isLive));
  });
}

function updateChartsForDefense(defKey) {
  const key = (defKey || "afp").toLowerCase();
  const hist = chartHistory[key];
  if (!hist || !raChart) return;

  activeChartHistoryKey = key;
  const raArm = latestResultsData?.matrix?.find(item =>
    item.defense?.toLowerCase() === key && item.mode?.toLowerCase() === "recall-aware"
  );

  if (raArm) {
    const flowCount = raArm.evaluated_flows != null ? Number(raArm.evaluated_flows) : null;
    const recall = Number(raArm.rolling_recall != null ? raArm.rolling_recall : raArm.recall);
    const intensity = Number.parseFloat(raArm.intensity);
    const sampleKey = `${recall}:${intensity}`;
    const isNewSample = flowCount != null && Number.isFinite(flowCount)
      ? hist.lastFlowCount != null && flowCount > hist.lastFlowCount
      : sampleKey !== hist.lastSampleKey;

    if (flowCount != null && Number.isFinite(flowCount)) hist.lastFlowCount = flowCount;
    if (
      isNewSample &&
      Number.isFinite(recall) &&
      Number.isFinite(intensity)
    ) {
      hist.labels.push(new Date().toLocaleTimeString([], { hour12: false }));
      hist.recall.push(recall);
      hist.intensity.push(intensity);
      hist.lastSampleKey = sampleKey;
      hist.seeded = true;
    }
  }

  raChart.data.datasets[0].data = hist.recall.map((value, index) => ({ x: index, y: value }));
  raChart.data.datasets[1].data = hist.intensity.map((value, index) => ({ x: index, y: value }));
  raChart.options.scales.y1.max = { afp: 0.00035, rs: 3, fs: 3, none: 1 }[key] || 1;
  applyChartView(hist.labels.length);
}

function updateChartTheme() {
  const isDark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
  const gridColor = isDark ? "rgba(100, 116, 139, 0.15)" : "rgba(203, 213, 225, 0.6)";
  const tickColor = isDark ? "#64748b" : "#475569";

  [raChart].forEach(ch => {
    if (!ch) return;
    ch.options.scales.x.ticks.color = tickColor;
    ch.options.scales.y.ticks.color = tickColor;
    ch.options.scales.y.grid.color = gridColor;
    ch.options.scales.y1.ticks.color = tickColor;
    ch.update();
  });
}

// -----------------------------------------------------------------------------
// Matrix, Summary & Takeaways Rendering
// -----------------------------------------------------------------------------
function renderMatrixTable(data) {
  const container = document.getElementById("c1-c7-container");
  if (!container) return;
  
  let matrix = data.matrix || [];
  if (!useLiveBenchmark) {
    matrix = STATIC_C1_C7_MATRIX;
  }
  const configs = data.controller_configs || {};

  if (!matrix || matrix.length === 0) {
    container.innerHTML = `<div style="text-align:center; padding:20px; color:var(--text-muted); width: 100%; grid-column: 1 / -1;">No evaluation data available.</div>`;
    return;
  }

  let html = "";
  const modes = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"];

  modes.forEach(mode => {
    const arm = matrix.find(m => m.mode.toUpperCase() === mode.toUpperCase() && m.defense.toLowerCase() === (window.currentSelectedDefense || "afp").toLowerCase());
    
    const cfg = configs[mode] || {};
    const win = cfg.window_size || "N/A";
    const tgt = cfg.Rmin ? (cfg.Rmin*100).toFixed(0) + "%" : "N/A";
    const rcrit = cfg.Rcritical ? (cfg.Rcritical*100).toFixed(0) + "%" : "N/A";
    const fastDecay = cfg.fast_decay ? cfg.fast_decay.toFixed(2) : "N/A";
    const slowDecay = cfg.slow_decay ? cfg.slow_decay.toFixed(2) : "N/A";
    const growth = cfg.growth_factor ? cfg.growth_factor.toFixed(2) : "N/A";

    html += `
      <div style="background: var(--bg-body); border: 1px solid var(--border-color); border-radius: 6px; padding: 10px; display: flex; flex-direction: column; gap: 8px; align-items: center; justify-content: flex-start; height: 100%;">
        <h3 style="font-size: 15px; font-weight: 800; text-transform: uppercase; margin: 0; color: var(--text-primary);">${mode}</h3>
        
        <div style="background: var(--bg-card-sub); border: 1px solid var(--border-color); border-radius: 4px; padding: 6px; font-size: 10px; width: 100%; text-align: left; color: var(--text-secondary);">
           <div style="display:flex; justify-content:space-between; margin-bottom: 2px;"><span>Target:</span> <strong style="color:var(--text-primary);">${tgt}</strong></div>
           <div style="display:flex; justify-content:space-between; margin-bottom: 2px;"><span>Critical:</span> <strong style="color:var(--text-primary);">${rcrit}</strong></div>
           <div style="display:flex; justify-content:space-between; margin-bottom: 2px;"><span>Window:</span> <strong style="color:var(--text-primary);">${win}</strong></div>
           <div style="display:flex; justify-content:space-between; margin-bottom: 2px;"><span>Fast Decay:</span> <strong style="color:var(--text-primary);">${fastDecay}</strong></div>
           <div style="display:flex; justify-content:space-between; margin-bottom: 2px;"><span>Slow Decay:</span> <strong style="color:var(--text-primary);">${slowDecay}</strong></div>
           <div style="display:flex; justify-content:space-between;"><span>Growth:</span> <strong style="color:var(--text-primary);">${growth}</strong></div>
        </div>
    `;

    if (arm) {
      const stateClass = (arm.state || "").toLowerCase();
      html += `
        
      `;
    } else {
      html += `<div style="text-align:center; padding: 20px 0; color:var(--text-muted); font-size:10px;">No data</div>`;
    }
    
    html += `</div>`;
  });

  container.innerHTML = html;
}

function renderSummaryTable(summary) {
  const tbody = document.getElementById("summary-tbody");
  if (!tbody) return;

  if (!useLiveBenchmark) {
    summary = STATIC_BENCHMARK_SUMMARY;
  }

  if (!summary || summary.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; padding:20px; color:var(--text-muted);">No summary data available.</td></tr>`;
    renderBaseRaComparisonChart(null);
    return;
  }

  const selectedSummary = summary.find(row => row.defense.toLowerCase() === currentSelectedDefense);
  renderBaseRaComparisonChart(selectedSummary || null);

  let html = "";
  summary.forEach(row => {
    const isCurrent = row.defense.toLowerCase() === currentSelectedDefense;
    if (!isCurrent) return;

    const isPositiveRec = row.delta_recall_num > 0;
    const deltaRecClass = isPositiveRec ? "positive" : (row.delta_recall_num < 0 ? "negative" : "neutral");

    const deltaPrecClass = (row.delta_prec && row.delta_prec.startsWith('+')) ? "positive" : ((row.delta_prec && row.delta_prec.startsWith('-')) ? "negative" : "neutral");
    const deltaF1Class = (row.delta_f1 && row.delta_f1.startsWith('+')) ? "positive" : ((row.delta_f1 && row.delta_f1.startsWith('-')) ? "negative" : "neutral");

    const evIsPositive = row.evasions_prevented_num > 0;
    const evClass = evIsPositive ? "positive" : (row.evasions_prevented_num < 0 ? "negative" : "neutral");

    let stateClass = "green";
    const stUpper = (row.controller_state || "").toUpperCase();
    if (stUpper.includes("ACTIVE") || stUpper.includes("YELLOW")) stateClass = "yellow";
    else if (stUpper.includes("RECOVERY") || stUpper.includes("RED")) stateClass = "red";
    else if (stUpper.includes("BYPASS")) stateClass = "bypassed";
    else stateClass = "green";

    const rowHighlight = ""; // No highlight needed since it's only one row

    html += `
      <tr style="${rowHighlight}">
        <td style="font-weight: 800; font-size: 14px;">${escapeHtml(row.defense).toUpperCase()}</td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 13px;">
           <span style="color: #3b82f6;">${escapeHtml(row.base_prec || "0.00%")}</span> / 
           <span style="color: #8b5cf6;">${escapeHtml(row.base_f1 || "0.00%")}</span> / 
           <span style="color: #10b981;">${escapeHtml(row.base_recall || "0.00%")}</span>
        </td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 13px;">
           <span style="color: #8b5cf6; font-weight: 700;">${escapeHtml(row.ra_prec || "0.00%")}</span> /
           <span style="color: #3b82f6; font-weight: 700;">${escapeHtml(row.ra_f1 || "0.00%")}</span> /
           <span style="color: #10b981; font-weight: 700;">${escapeHtml(row.ra_recall || "0.00%")}</span>
        </td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 13px;">
          <span class="delta-pill ${deltaPrecClass}">${escapeHtml(row.delta_prec || "0.00%")}</span> / 
          <span class="delta-pill ${deltaF1Class}">${escapeHtml(row.delta_f1 || "0.00%")}</span> / 
          <span class="delta-pill ${deltaRecClass}">${escapeHtml(row.delta_recall || "0.00%")}</span>
        </td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 13px;">
          <span class="delta-pill ${evClass}">${escapeHtml(row.evasions_prevented || "0")}</span>
        </td>
      </tr>
    `;
  });

  tbody.innerHTML = html;
}

function renderBaseRaComparisonChart(row) {
  const canvas = document.getElementById("base-ra-comparison-chart");
  const title = document.getElementById("base-ra-comparison-chart-title");
  const note = document.getElementById("base-ra-comparison-chart-note");
  if (!canvas || !title || !note) return;

  if (!row) {
    title.textContent = "Base vs Recall-Aware Scores";
    note.textContent = "No comparison metrics are available for this defense.";
    if (baseRaComparisonChart) {
      baseRaComparisonChart.data.datasets = [];
      baseRaComparisonChart.update("none");
    }
    return;
  }

  const metrics = [
    { key: "prec", label: "Precision" },
    { key: "f1", label: "F1 score" },
    { key: "recall", label: "Recall" }
  ];
  const parsePercent = value => {
    const parsed = Number.parseFloat(value == null ? "" : String(value));
    return Number.isFinite(parsed) ? parsed : null;
  };
  const baseValues = metrics.map(metric => parsePercent(row[`base_${metric.key}`]));
  const raValues = metrics.map(metric => parsePercent(row[`ra_${metric.key}`]));
  const allValues = [...baseValues, ...raValues].filter(Number.isFinite);
  if (!allValues.length) {
    title.textContent = `${row.defense.toUpperCase()}: Base vs Recall-Aware Scores`;
    note.textContent = "No valid comparison metrics are available.";
    if (baseRaComparisonChart) {
      baseRaComparisonChart.data.datasets = [];
      baseRaComparisonChart.update("none");
    }
    return;
  }

  title.textContent = `${row.defense.toUpperCase()}: Base vs Recall-Aware Scores`;
  note.textContent = "The connector shows Recall-Aware minus Base; hover to see the change in percentage points.";
  const yMin = Math.max(0, Math.floor(Math.min(...allValues) - 2));
  const yMax = Math.min(100, Math.ceil(Math.max(...allValues) + 1));
  const datasets = [
    {
      label: "Base",
      data: metrics.map((metric, index) => ({ x: baseValues[index], y: metric.label })),
      borderColor: "#94a3b8",
      backgroundColor: "#94a3b8",
      pointStyle: "circle"
    },
    {
      label: "Recall-Aware",
      data: metrics.map((metric, index) => ({ x: raValues[index], y: metric.label })),
      borderColor: "#10b981",
      backgroundColor: "#10b981",
      pointStyle: "rectRot"
    }
  ].map(dataset => ({
    ...dataset,
    pointRadius: 6,
    pointHoverRadius: 8
  }));
  const connectorPlugin = {
    id: "baseRaDumbbellConnectors",
    beforeDatasetsDraw: chart => {
      const basePoints = chart.getDatasetMeta(0).data;
      const raPoints = chart.getDatasetMeta(1).data;
      const { ctx, chartArea } = chart;
      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.right - chartArea.left, chartArea.bottom - chartArea.top);
      ctx.clip();
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 2;
      for (let index = 0; index < Math.min(basePoints.length, raPoints.length); index += 1) {
        if (basePoints[index].skip || raPoints[index].skip) continue;
        ctx.beginPath();
        ctx.moveTo(basePoints[index].x, basePoints[index].y);
        ctx.lineTo(raPoints[index].x, raPoints[index].y);
        ctx.stroke();
      }
      ctx.restore();
    }
  };
  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "nearest", intersect: true },
    plugins: {
      legend: { position: "bottom", labels: { color: "#94a3b8" } },
      tooltip: {
        callbacks: {
          title: items => items[0].raw.y,
          label: context => `${context.dataset.label}: ${Number(context.parsed.x).toFixed(2)}%`,
          afterBody: items => {
            const metric = metrics.find(item => item.label === items[0].raw.y);
            const delta = parsePercent(row[`delta_${metric.key}`]);
            if (delta === null) return "";
            return `Impact (Recall-Aware - Base): ${delta >= 0 ? "+" : ""}${delta.toFixed(2)} pp`;
          }
        }
      }
    },
    scales: {
      x: {
        type: "linear",
        min: yMin,
        max: yMax > yMin ? yMax : Math.min(100, yMin + 1),
        title: { display: true, text: "Score (%)", color: "#94a3b8" },
        ticks: {
          color: "#64748b",
          callback: value => `${Number(value).toFixed(0)}%`
        },
        grid: { color: "rgba(148, 163, 184, 0.12)" }
      },
      y: {
        type: "category",
        labels: metrics.map(metric => metric.label),
        title: { display: true, text: "Metric", color: "#94a3b8" },
        ticks: { color: "#64748b" },
        grid: { color: "rgba(148, 163, 184, 0.12)" }
      }
    }
  };

  if (baseRaComparisonChart) {
    baseRaComparisonChart.data.labels = metrics.map(metric => metric.label);
    baseRaComparisonChart.data.datasets = datasets;
    baseRaComparisonChart.options = options;
    baseRaComparisonChart.update("none");
    return;
  }

  baseRaComparisonChart = new Chart(canvas, {
    type: "scatter",
    data: { datasets },
    options,
    plugins: [connectorPlugin]
  });
}

function renderConfigSummaryTable(matrix) {
  const tbody = document.getElementById("config-summary-tbody");
  if (!tbody) return;

  if (!useLiveBenchmark) {
    matrix = STATIC_C1_C7_MATRIX;
  }

  if (!matrix || matrix.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; padding:20px; color:var(--text-muted);">No config summary data available.</td></tr>`;
    renderConfigComparisonChart([]);
    return;
  }

  const modes = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"];
  const currentDef = window.currentSelectedDefense || "afp";

  const baseArm = matrix.find(m => m.mode.toLowerCase() === "base" && m.defense.toLowerCase() === currentDef) || { recall: 0, f1: 0, precision: 0 };
  
  const getVal = (arm, key) => {
    if (arm[key] != null) return arm[key];
    const s = arm[key + "_str"];
    if (!s) return 0;
    return parseFloat(s.replace('%', '').replace(' pp', '')) / 100;
  };

  const baseRec = getVal(baseArm, "recall");
  const baseF1 = getVal(baseArm, "f1");
  const basePrec = getVal(baseArm, "precision");

  const baseRecStr = baseArm.recall_str || (baseRec * 100).toFixed(2) + "%";
  const baseF1Str = baseArm.f1_str || (baseF1 * 100).toFixed(2) + "%";
  const basePrecStr = baseArm.precision_str || (basePrec * 100).toFixed(2) + "%";
  
  const configArms = modes
    .map(mode => matrix.find(m => m.mode.toUpperCase() === mode && m.defense.toLowerCase() === currentDef))
    .filter(Boolean);
  renderConfigComparisonChart(configArms.map(arm => ({
    config: arm.mode.toUpperCase(),
    precision: getVal(arm, "precision") * 100,
    f1: getVal(arm, "f1") * 100,
    recall: getVal(arm, "recall") * 100
  })));

  let html = "";

  configArms.forEach(arm => {
    const mode = arm.mode.toUpperCase();

    const armRec = getVal(arm, "recall");
    const armF1 = getVal(arm, "f1");
    const armPrec = getVal(arm, "precision");

    const diffRec = (armRec - baseRec) * 100;
    const diffF1 = (armF1 - baseF1) * 100;
    const diffPrec = (armPrec - basePrec) * 100;

    const deltaRecClass = diffRec > 0 ? "positive" : (diffRec < 0 ? "negative" : "neutral");
    const deltaF1Class = diffF1 > 0 ? "positive" : (diffF1 < 0 ? "negative" : "neutral");
    const deltaPrecClass = diffPrec > 0 ? "positive" : (diffPrec < 0 ? "negative" : "neutral");

    const stUpper = (arm.state || "").toUpperCase();
    let stateClass = "green";
    if (stUpper.includes("ACTIVE") || stUpper.includes("YELLOW")) stateClass = "yellow";
    else if (stUpper.includes("RECOVERY") || stUpper.includes("RED")) stateClass = "red";
    else if (stUpper.includes("BYPASS")) stateClass = "bypassed";

    const armRecStr = arm.recall_str || (armRec * 100).toFixed(2) + "%";
    const armF1Str = arm.f1_str || (armF1 * 100).toFixed(2) + "%";
    const armPrecStr = arm.precision_str || (armPrec * 100).toFixed(2) + "%";

    html += `
      <tr>
        <td style="font-weight: 700; font-size: 13px;">${mode}</td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 11px;">
           <span style="color: #8b5cf6; font-weight: 700;">${armPrecStr}</span> /
           <span style="color: #3b82f6; font-weight: 700;">${armF1Str}</span> /
           <span style="color: #10b981; font-weight: 700;">${armRecStr}</span>
        </td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 11px; color: var(--text-muted);">
           N/A
        </td>
        <td style="text-align: center; font-family: var(--font-mono, monospace); font-size: 11px; color: var(--text-muted);">
          N/A
        </td>
      </tr>
    `;
  });

  tbody.innerHTML = html;
}

function renderConfigComparisonChart(configs) {
  const canvas = document.getElementById("config-comparison-chart");
  const note = document.getElementById("config-comparison-chart-note");
  if (!canvas || !note) return;

  if (!configs.length) {
    note.textContent = "No configuration metrics are available for this defense.";
    if (configComparisonChart) {
      configComparisonChart.data.labels = [];
      configComparisonChart.data.datasets = [];
      configComparisonChart.update("none");
    }
    return;
  }

  const values = configs.flatMap(config => [config.precision, config.f1, config.recall]);
  const yMin = Math.max(0, Math.floor(Math.min(...values) - 2));
  const yMax = Math.min(100, Math.ceil(Math.max(...values) + 1));
  const datasets = [
    { key: "precision", label: "Precision", color: "#8b5cf6" },
    { key: "f1", label: "F1 score", color: "#3b82f6" },
    { key: "recall", label: "Recall", color: "#10b981" }
  ].map(metric => ({
    label: metric.label,
    data: configs.map(config => config[metric.key]),
    borderColor: metric.color,
    backgroundColor: metric.color,
    borderWidth: 2,
    pointRadius: 3,
    pointHoverRadius: 5,
    tension: 0.15,
    fill: false
  }));
  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { position: "bottom", labels: { color: "#94a3b8" } },
      tooltip: {
        callbacks: {
          title: items => `Configuration ${configs[items[0].dataIndex].config}`,
          label: context => `${context.dataset.label}: ${Number(context.parsed.y).toFixed(2)}%`
        }
      }
    },
    scales: {
      x: {
        title: { display: true, text: "Configuration", color: "#94a3b8" },
        ticks: { color: "#64748b" },
        grid: { color: "rgba(148, 163, 184, 0.12)" }
      },
      y: {
        min: yMin,
        max: yMax > yMin ? yMax : Math.min(100, yMin + 1),
        title: { display: true, text: "Score (%)", color: "#94a3b8" },
        ticks: {
          color: "#64748b",
          callback: value => `${Number(value).toFixed(0)}%`
        },
        grid: { color: "rgba(148, 163, 184, 0.12)" }
      }
    }
  };

  note.textContent = "Y-axis is zoomed to show metric differences.";
  if (configComparisonChart) {
    configComparisonChart.data.labels = configs.map(config => config.config);
    configComparisonChart.data.datasets = datasets;
    configComparisonChart.options = options;
    configComparisonChart.update("none");
    return;
  }

  configComparisonChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: configs.map(config => config.config),
      datasets
    },
    options
  });
}

function renderSensitivityEvidenceTable() {
  const tbody = document.getElementById("research-sensitivity-evidence-body");
  if (!tbody) return;

  const defenseOrder = ["afp", "rs", "fs"];
  const modeOrder = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"];
  const results = [...STATIC_C1_C7_MATRIX];
  if (sensitivityEvidenceSort.key) {
    const sortValue = {
      defense: row => row.defense,
      config: row => Number.parseInt(row.mode.slice(1), 10),
      precision: row => Number.parseFloat(row.precision_str),
      f1: row => Number.parseFloat(row.f1_str),
      recall: row => Number.parseFloat(row.recall_str)
    }[sensitivityEvidenceSort.key];
    const direction = sensitivityEvidenceSort.direction === "asc" ? 1 : -1;
    results.sort((a, b) => {
      const left = sortValue(a);
      const right = sortValue(b);
      const comparison = typeof left === "number"
        ? left - right
        : String(left).localeCompare(String(right));
      return comparison * direction;
    });
  } else {
    results.sort((a, b) => {
      const defenseDifference = defenseOrder.indexOf(a.defense) - defenseOrder.indexOf(b.defense);
      return defenseDifference || modeOrder.indexOf(a.mode) - modeOrder.indexOf(b.mode);
    });
  }

  tbody.innerHTML = results.map(row => `
    <tr>
      <td>${escapeHtml(row.defense.toUpperCase())}</td>
      <td>${escapeHtml(row.mode)}</td>
      <td>${escapeHtml(row.precision_str)}</td>
      <td>${escapeHtml(row.f1_str)}</td>
      <td>${escapeHtml(row.recall_str)}</td>
    </tr>
  `).join("");
  updateSensitivityEvidenceSortControls();
}

function initSensitivityEvidenceTableSort() {
  const table = document.getElementById("sensitivity-evidence-table");
  const thead = table?.querySelector("thead");
  if (!thead) return;

  thead.addEventListener("click", event => {
    const button = event.target.closest("button[data-sensitivity-sort]");
    if (!button) return;

    const key = button.dataset.sensitivitySort;
    if (sensitivityEvidenceSort.key === key) {
      sensitivityEvidenceSort.direction = sensitivityEvidenceSort.direction === "asc" ? "desc" : "asc";
    } else {
      sensitivityEvidenceSort = { key, direction: "asc" };
    }

    renderSensitivityEvidenceTable();
  });
}

function updateSensitivityEvidenceSortControls() {
  const table = document.getElementById("sensitivity-evidence-table");
  if (!table) return;

  table.querySelectorAll("th").forEach(th => {
    const button = th.querySelector("button[data-sensitivity-sort]");
    if (!button) return;

    const active = button.dataset.sensitivitySort === sensitivityEvidenceSort.key;
    if (active) {
      th.setAttribute("aria-sort", sensitivityEvidenceSort.direction === "asc" ? "ascending" : "descending");
    } else {
      th.removeAttribute("aria-sort");
    }
    const indicator = button.querySelector(".sensitivity-sort-indicator");
    if (indicator) {
      indicator.textContent = active
        ? (sensitivityEvidenceSort.direction === "asc" ? "▲" : "▼")
        : "↕";
    }
  });
}

function initAppendixBatchLogExplorer() {
  const details = document.getElementById("study-evidence-details");
  const metricSelect = document.getElementById("appendix-batch-metric");
  const searchInput = document.getElementById("appendix-batch-search");
  const tbody = document.getElementById("appendix-batch-log-body");
  if (!details || !metricSelect || !searchInput || !tbody) return;

  details.addEventListener("toggle", () => {
    if (details.open) renderAppendixBatchChart();
  });
  metricSelect.addEventListener("change", renderAppendixBatchChart);
  searchInput.addEventListener("input", () => renderAppendixBatchTable(searchInput.value));
  tbody.addEventListener("click", event => {
    const row = event.target.closest("tr[data-batch]");
    if (row) focusAppendixBatch(Number(row.dataset.batch));
  });

  renderAppendixBatchSummary();
  renderAppendixBatchTable("");
}

function renderAppendixBatchSummary() {
  const summary = appendixBatchData.summary;
  const flowCount = document.getElementById("appendix-log-flow-count");
  const precision = document.getElementById("appendix-log-precision");
  const recall = document.getElementById("appendix-log-recall");
  const f1 = document.getElementById("appendix-log-f1");
  if (!flowCount || !precision || !recall || !f1) return;

  flowCount.textContent = summary ? Number(summary.sample_count).toLocaleString() : "—";
  precision.textContent = formatLiveMetric(summary?.precision);
  recall.textContent = formatLiveMetric(summary?.recall);
  f1.textContent = formatLiveMetric(summary?.f1);
}

function formatLiveMetric(value) {
  return value == null || !Number.isFinite(Number(value)) ? "—" : `${Number(value).toFixed(2)}%`;
}

function formatAppendixIntensity(value) {
  const intensity = Number(value);
  if (!Number.isFinite(intensity) || intensity === 0) return "0";
  if (intensity >= 0.0001) return intensity.toFixed(7).replace(/0+$/, "").replace(/\.$/, "");
  return intensity.toExponential(4);
}

function renderAppendixBatchTable(searchText) {
  const tbody = document.getElementById("appendix-batch-log-body");
  const countEl = document.getElementById("appendix-batch-row-count");
  if (!tbody || !appendixBatchData) return;

  const query = String(searchText || "").replace(/\D/g, "");
  const rows = appendixBatchData.batches.filter(batch =>
    !query || String(batch.batch).includes(query)
  );
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="11">${appendixBatchData.batches.length
      ? "No batches match this search."
      : "Start Compute Live Benchmark to populate live batch results."}</td></tr>`;
    if (countEl) countEl.textContent = `Showing 0 of ${appendixBatchData.batches.length} batches`;
    return;
  }

  tbody.innerHTML = rows.map(batch => `
    <tr data-batch="${batch.batch}"${batch.batch === focusedAppendixBatch ? ' class="is-focused"' : ""}>
      <td>${batch.batch}</td>
      <td>${Number(batch.sample_count).toLocaleString()}</td>
      <td>${Number(batch.tp).toLocaleString()}</td>
      <td>${Number(batch.fp).toLocaleString()}</td>
      <td>${Number(batch.tn).toLocaleString()}</td>
      <td>${Number(batch.fn).toLocaleString()}</td>
      <td>${formatLiveMetric(batch.precision)}</td>
      <td>${formatLiveMetric(batch.recall)}</td>
      <td>${formatLiveMetric(batch.f1)}</td>
      <td><span class="appendix-batch-state ${appendixBatchStateClass(batch.state)}">${escapeHtml(batch.state)}</span></td>
      <td>${batch.intensity == null ? "—" : formatAppendixIntensity(batch.intensity)}</td>
    </tr>
  `).join("");

  if (countEl) countEl.textContent = `Showing ${rows.length} of ${appendixBatchData.batches.length} batches`;
}

function appendixBatchStateClass(state) {
  const normalized = String(state || "").toUpperCase();
  if (normalized.includes("RECOVERY") || normalized.includes("RED")) return "red";
  if (normalized.includes("ACTIVE") || normalized.includes("YELLOW")) return "yellow";
  return "green";
}

function focusAppendixBatch(batchNumber) {
  focusedAppendixBatch = batchNumber;
  document.querySelectorAll("#appendix-batch-log-body tr.is-focused").forEach(row => {
    row.classList.remove("is-focused");
  });
  const row = document.querySelector(`#appendix-batch-log-body tr[data-batch="${batchNumber}"]`);
  if (row) row.classList.add("is-focused");
}

function renderAppendixBatchChart() {
  const canvas = document.getElementById("chart-appendix-batches");
  const metricSelect = document.getElementById("appendix-batch-metric");
  if (!canvas || !metricSelect || typeof Chart === "undefined") return;

  const batches = appendixBatchData.batches;
  if (batches.length === 0) {
    if (appendixBatchChart) {
      appendixBatchChart.destroy();
      appendixBatchChart = null;
      appendixBatchChartMetric = null;
    }
    return;
  }

  const metric = metricSelect.value;
  if (appendixBatchChart && appendixBatchChartMetric !== metric) {
    appendixBatchChart.destroy();
    appendixBatchChart = null;
    appendixBatchChartMetric = null;
  }
  const isIntensity = metric === "intensity";
  const lowestScore = batches.reduce((lowest, batch) => {
    const value = Number(batch[metric]);
    return Number.isFinite(value) ? Math.min(lowest, value) : lowest;
  }, Infinity);
  const scoreMinimum = Number.isFinite(lowestScore)
    ? Math.max(0, Math.min(60, Math.floor(lowestScore / 10) * 10))
    : 60;
  const labels = batches.map(batch => batch.batch);
  const stateColors = {
    red: "#f87171",
    yellow: "#fbbf24",
    green: "#34d399"
  };
  const label = isIntensity
    ? "Mean perturbation intensity"
    : `Batch ${metric.charAt(0).toUpperCase()}${metric.slice(1)}`;
  const dataset = {
    label,
    data: batches.map(batch => batch[metric]),
    showLine: true,
    borderColor: "#60a5fa",
    backgroundColor: "#60a5fa",
    pointBackgroundColor: batches.map(batch => stateColors[appendixBatchStateClass(batch.state)]),
    pointBorderColor: batches.map(batch => stateColors[appendixBatchStateClass(batch.state)]),
    pointRadius: 2.5,
    pointHoverRadius: 6,
    pointBorderWidth: 0,
    borderWidth: 1.5,
    tension: 0.15,
    fill: false
  };
  const yScale = {
    type: "linear",
    min: isIntensity ? 0 : scoreMinimum,
    max: isIntensity ? undefined : 100,
    title: {
      display: true,
      text: isIntensity ? "Mean intensity" : "Score (%)",
      color: "#94a3b8"
    },
    grid: { color: "rgba(148, 163, 184, 0.12)" },
    ticks: {
      color: "#64748b",
      callback: value => isIntensity
        ? Number(value).toPrecision(2)
        : `${Number(value).toFixed(0)}%`
    }
  };

  if (appendixBatchChart) {
    appendixBatchChart.data.labels = labels;
    appendixBatchChart.data.datasets[0] = dataset;
    appendixBatchChart.options.scales.y = yScale;
    appendixBatchChart.update("none");
    return;
  }

  appendixBatchChart = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: [dataset]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "nearest", intersect: true },
      onHover: (event, elements) => {
        if (elements.length) {
          const batch = appendixBatchData.batches[elements[0].index];
          if (batch) focusAppendixBatch(batch.batch);
        }
      },
      onClick: (event, elements, chart) => {
        if (!elements.length) return;
        const element = elements[0];
        const batch = appendixBatchData.batches[element.index];
        if (!batch) return;
        focusAppendixBatch(batch.batch);
        chart.setActiveElements([element]);
        chart.tooltip.setActiveElements([element], { x: event.x, y: event.y });
        chart.update();
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: items => {
              const batch = appendixBatchData.batches[items[0].dataIndex];
              return `Batch ${batch.batch} | ${batch.state} | ${batch.attack_count}/${LIVE_BATCH_ATTACKS} attacks`;
            },
            label: context => {
              const batch = appendixBatchData.batches[context.dataIndex];
              const metricValue = isIntensity
                ? (batch.intensity == null ? "N/A" : formatAppendixIntensity(batch.intensity))
                : formatLiveMetric(batch[metric]);
              const rollingRecall = batch.rolling_recall == null
                ? "N/A"
                : `${Number(batch.rolling_recall).toFixed(2)}%`;
              return [
                `${label}: ${metricValue}`,
                `Mean intensity used: ${batch.intensity == null ? "N/A" : formatAppendixIntensity(batch.intensity)}`,
                `TP ${batch.tp} | FP ${batch.fp} | TN ${batch.tn} | FN ${batch.fn}`,
                `Precision ${formatLiveMetric(batch.precision)} | Recall ${formatLiveMetric(batch.recall)} | F1 ${formatLiveMetric(batch.f1)}`,
                `Controller rolling recall: ${rollingRecall}`
              ];
            }
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Batch", color: "#94a3b8" },
          grid: { display: false },
          ticks: { color: "#64748b", maxTicksLimit: 12 }
        },
        y: yScale
      }
    }
  });
  appendixBatchChartMetric = metric;
}

function setupSensitivityEvidenceCharts() {
  const details = document.getElementById("study-evidence-details");
  if (!details) return;

  details.addEventListener("toggle", () => {
    if (details.open) renderSensitivityEvidenceCharts();
  });
}

function renderSensitivityEvidenceCharts() {
  if (typeof Chart === "undefined") return;

  const definitions = [
    { id: "chart-sensitivity-precision", metric: "precision", min: 99.3, max: 100, step: 0.1 },
    { id: "chart-sensitivity-f1", metric: "f1", min: 94, max: 97, step: 0.5 },
    { id: "chart-sensitivity-recall", metric: "recall", min: 89.5, max: 94, step: 0.5 }
  ];
  const defenses = [
    { key: "afp", label: "AFP", color: "#3b82f6" },
    { key: "rs", label: "RS", color: "#ef4444" },
    { key: "fs", label: "FS", color: "#10b981" }
  ];
  const modes = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"];

  definitions.forEach(definition => {
    const canvas = document.getElementById(definition.id);
    if (!canvas) return;

    const datasets = defenses.map(defense => ({
      label: defense.label,
      data: modes.map(mode => {
        const row = STATIC_C1_C7_MATRIX.find(result =>
          result.defense === defense.key && result.mode === mode
        );
        return row ? Number.parseFloat(row[`${definition.metric}_str`]) : null;
      }),
      borderColor: defense.color,
      backgroundColor: defense.color,
      borderWidth: 2,
      pointRadius: 3,
      pointHoverRadius: 5,
      tension: 0.15,
      fill: false
    }));

    const chart = sensitivityEvidenceChartInstances[definition.id];
    if (chart) {
      chart.data.labels = modes;
      chart.data.datasets = datasets;
      chart.resize();
      chart.update();
      return;
    }

    sensitivityEvidenceChartInstances[definition.id] = new Chart(canvas, {
      type: "line",
      data: { labels: modes, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { intersect: false, mode: "index" },
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#94a3b8", boxWidth: 10, usePointStyle: true, font: { size: 10 } }
          },
          tooltip: {
            callbacks: {
              label: context => `${context.dataset.label}: ${context.parsed.y.toFixed(2)}%`
            }
          }
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: "#64748b", font: { size: 10 } }
          },
          y: {
            min: definition.min,
            max: definition.max,
            title: {
              display: true,
              text: `${definition.min.toFixed(1)}-${definition.max.toFixed(1)}%`,
              color: "#64748b",
              font: { size: 9 }
            },
            grid: { color: "rgba(100, 116, 139, 0.15)" },
            ticks: {
              stepSize: definition.step,
              color: "#64748b",
              font: { size: 9 },
              callback: value => `${Number(value).toFixed(1)}%`
            }
          }
        }
      }
    });
  });
}

function renderTakeaways(takeaways) {
  const box = document.getElementById("takeaways-box");
  if (!box) return;

  if (!liveBenchmarkRunStarted) {
    box.innerHTML = `
      <div class="takeaway-item">
        <span class="takeaway-bullet">&#9679;</span>
        <div>Start Compute Live Benchmark to populate findings from the current stream.</div>
      </div>
    `;
    return;
  }

  renderLiveBenchmarkTakeaways();
}

function beginLiveBenchmarkBatchLog() {
  liveBenchmarkRunStarted = true;
  liveBenchmarkCollecting = true;
  liveBenchmarkDefense = currentSelectedDefense.toUpperCase();
  liveBenchmarkCounts = { sample_count: 0, tp: 0, fp: 0, tn: 0, fn: 0 };
  appendixBatchData = { batches: [], summary: null };
  focusedAppendixBatch = null;

  const search = document.getElementById("appendix-batch-search");
  if (search) search.value = "";
  const subtitle = document.getElementById("appendix-batch-log-subtitle");
  if (subtitle) subtitle.textContent = `${liveBenchmarkDefense} · Recall-Aware · batches close every ${LIVE_BATCH_ATTACKS} attack flows`;
  setLiveBatchLogStatus("LIVE", "Waiting for ground-truth-labeled flows from the live benchmark stream.");
  renderAppendixBatchSummary();
  renderAppendixBatchTable("");
  renderAppendixBatchChart();
  renderLiveBenchmarkTakeaways();
}

function setLiveBatchLogStatus(label, note) {
  const tag = document.getElementById("appendix-batch-log-tag");
  const noteEl = document.getElementById("appendix-batch-log-note");
  const configNote = document.getElementById("appendix-batch-config-note");
  if (tag) tag.textContent = label;
  if (noteEl) noteEl.textContent = note;
  if (configNote) {
    configNote.textContent =
      `Each batch closes after ${LIVE_BATCH_ATTACKS} ground-truth attack flows; all scored flows in that interval are included. Unlabeled flows are excluded.`;
  }
}

function recordLiveBenchmarkFlow(entry) {
  if (!liveBenchmarkCollecting || !entry || entry.is_query) return;
  const groundTruth = String(entry.ground_truth_status || "").match(/^(?:Dataset|Simulator):\s*([01])$/);
  const prediction = entry.status === "Attack" ? 1 : entry.status === "Benign" ? 0 : null;
  if (!groundTruth || prediction == null) return;

  const defense = String(entry.defense || liveBenchmarkDefense || "").toUpperCase();
  if (liveBenchmarkDefense && defense !== liveBenchmarkDefense) return;

  let batch = appendixBatchData.batches[appendixBatchData.batches.length - 1];
  if (!batch || batch.attack_count >= LIVE_BATCH_ATTACKS) {
    batch = {
      batch: appendixBatchData.batches.length + 1,
      sample_count: 0,
      attack_count: 0,
      tp: 0,
      fp: 0,
      tn: 0,
      fn: 0,
      intensity_sum: 0,
      intensity_count: 0,
      intensity: null,
      precision: null,
      recall: null,
      f1: null,
      rolling_recall: null,
      state: "STABLE"
    };
    appendixBatchData.batches.push(batch);
  }

  const actual = Number(groundTruth[1]);
  batch.sample_count += 1;
  liveBenchmarkCounts.sample_count += 1;
  if (actual === 1) batch.attack_count += 1;
  if (actual === 1 && prediction === 1) {
    batch.tp += 1;
    liveBenchmarkCounts.tp += 1;
  } else if (actual === 1) {
    batch.fn += 1;
    liveBenchmarkCounts.fn += 1;
  } else if (prediction === 1) {
    batch.fp += 1;
    liveBenchmarkCounts.fp += 1;
  } else {
    batch.tn += 1;
    liveBenchmarkCounts.tn += 1;
  }

  const intensity = Number(entry.intensity);
  if (Number.isFinite(intensity)) {
    batch.intensity_sum += intensity;
    batch.intensity_count += 1;
    batch.intensity = batch.intensity_sum / batch.intensity_count;
  }

  const arm = latestResultsData?.matrix?.find(item =>
    item.defense?.toUpperCase() === defense && item.mode?.toLowerCase() === "recall-aware"
  );
  if (arm) {
    batch.state = arm.state || batch.state;
    const rollingRecall = arm.rolling_recall != null ? Number(arm.rolling_recall) : Number(arm.recall);
    batch.rolling_recall = Number.isFinite(rollingRecall) ? rollingRecall * 100 : null;
  }

  updateLiveBatchMetrics(batch);
  appendixBatchData.summary = { ...liveBenchmarkCounts };
  updateLiveBatchMetrics(appendixBatchData.summary);
  renderAppendixBatchSummary();
  const search = document.getElementById("appendix-batch-search");
  renderAppendixBatchTable(search ? search.value : "");
  const details = document.getElementById("study-evidence-details");
  if (details && details.open) renderAppendixBatchChart();
  renderLiveBenchmarkTakeaways();
}

function updateLiveBatchMetrics(counts) {
  const precisionDenominator = counts.tp + counts.fp;
  const recallDenominator = counts.tp + counts.fn;
  counts.precision = precisionDenominator ? (counts.tp / precisionDenominator) * 100 : null;
  counts.recall = recallDenominator ? (counts.tp / recallDenominator) * 100 : null;
  counts.f1 = counts.precision != null && counts.recall != null && counts.precision + counts.recall
    ? (2 * counts.precision * counts.recall) / (counts.precision + counts.recall)
    : null;
}

function renderLiveBenchmarkTakeaways() {
  const box = document.getElementById("takeaways-box");
  if (!box) return;
  if (!liveBenchmarkRunStarted) {
    box.innerHTML = `
      <div class="takeaway-item">
        <span class="takeaway-bullet">&#9679;</span>
        <div>Start Compute Live Benchmark to populate findings from the current stream.</div>
      </div>
    `;
    return;
  }

  const summary = appendixBatchData.summary;
  if (!summary || summary.sample_count === 0) {
    box.innerHTML = `
      <div class="takeaway-item">
        <span class="takeaway-bullet">&#9679;</span>
        <div><strong>Live benchmark:</strong> waiting for ground-truth-labeled flows.</div>
      </div>
    `;
    return;
  }

  const latestBatch = appendixBatchData.batches[appendixBatchData.batches.length - 1];
  const state = latestBatch ? latestBatch.state : "Awaiting data";
  const precision = summary.precision == null ? "N/A" : `${summary.precision.toFixed(2)}%`;
  const recall = summary.recall == null ? "N/A" : `${summary.recall.toFixed(2)}%`;
  const f1 = summary.f1 == null ? "N/A" : `${summary.f1.toFixed(2)}%`;
  const meanIntensity = latestBatch && latestBatch.intensity != null
    ? formatAppendixIntensity(latestBatch.intensity)
    : "N/A";

  box.innerHTML = `
    <div class="takeaway-item">
      <span class="takeaway-bullet">&#9679;</span>
      <div><strong>Live run:</strong> ${Number(summary.sample_count).toLocaleString()} scored flows · ${appendixBatchData.batches.length} batches · Precision ${precision} · Recall ${recall} · F1 ${f1}.</div>
    </div>
    <div class="takeaway-item">
      <span class="takeaway-bullet">&#9679;</span>
      <div><strong>Current controller:</strong> ${escapeHtml(state)} · mean intensity used in the latest batch ${escapeHtml(meanIntensity)}.</div>
    </div>
  `;
}

// -----------------------------------------------------------------------------
// Reset Baseline & CSV Export
// -----------------------------------------------------------------------------
async function handleResetResults() {
  if (!confirm("Are you sure you want to reset live metrics back to the clean reference baseline?")) {
    return;
  }
  try {
    const res = await fetch("/api/dashboard/reset", { method: "POST" });
    if (res.ok) {
      await fetchResults();
    }
  } catch (e) {
    alert("Reset failed: " + e);
  }
}

function exportResultsCSV() {
  if (!latestResultsData) return;

  let csv = "CROSS-DEFENSE EVALUATION MATRIX (10000 BATCHES REFERENCE)\n";
  csv += "Defense,Mode,TP,FN,FP,TN,Recall,Precision,F1,FPR,Intensity,State\n";

  (latestResultsData.matrix || []).forEach(r => {
    csv += `"${r.defense}","${r.mode}",${r.tp},${r.fn},${r.fp},${r.tn},"${r.recall_str}","${r.precision_str}","${r.f1_str}","${r.fpr_str}","${r.intensity}","${r.state}"\n`;
  });

  csv += "\nOPERATOR SUMMARY: BASE vs. RECALL-AWARE COMPARISON & IMPACT DELTAS\n";
  csv += "Defense,Base Recall,RA Recall,Delta Recall,Evasions Prevented,Intensity Shift,Controller State\n";

  (latestResultsData.summary || []).forEach(s => {
    csv += `"${s.defense}","${s.base_recall}","${s.ra_recall}","${s.delta_recall}","${s.evasions_prevented}","${s.intensity_shift}","${s.controller_state}"\n`;
  });

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `cross_defense_evaluation_summary_${Date.now()}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

const RESEARCH_CHART_DATA = {
  "base_vs_c1": {
    "labels": ["AFP", "Feature Squeezing (FS)", "Randomized Smoothing (RS)"],
    "base_recall": [80.23, 92.68, 80.57],
    "c1_recall": [93.19, 93.45, 93.21],
    "base_f1": [88.94, 96.11, 89.16],
    "c1_f1": [96.25, 96.47, 96.27],
    "prec_diff": [-0.36, -0.13, -0.36]
  },
  "afp_scenario": {
    "labels": ["Silent Probing", "Surrogate Transfer", "Decision Boundary"],
    "base_recall": [80.66, 80.62, 79.40],
    "c1_recall": [93.70, 93.64, 92.25]
  },
  "sensitivity_recall": {
    "labels": ["C1", "C2", "C3", "C4", "C5", "C6", "C7"],
    "afp": [93.18, 93.17, 93.20, 90.07, 93.39, 92.56, 93.40],
    "fs": [93.46, 93.47, 93.43, 92.72, 93.48, 93.46, 93.46],
    "rs": [93.21, 93.23, 93.23, 90.12, 93.40, 92.61, 93.43]
  }
};

let researchChartsInstance = {};
let sensitivityEvidenceChartInstances = {};

function renderResearchCharts() {
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { labels: { color: '#94a3b8', font: { size: 10, family: 'var(--font-sans)' } } },
      tooltip: {
        backgroundColor: 'rgba(15, 23, 42, 0.9)',
        titleColor: '#fff',
        bodyColor: '#cbd5e1',
        borderColor: 'rgba(255,255,255,0.1)',
        borderWidth: 1,
        padding: 10,
        callbacks: {
          label: function(context) {
            let label = context.dataset.label || '';
            if (label) { label += ': '; }
            if (context.parsed.y !== null) { label += context.parsed.y + (context.chart.canvas.id === 'chart-prec-diff' ? ' pp' : '%'); }
            return label;
          }
        }
      }
    },
    scales: {
      y: {
        grid: { color: 'rgba(255, 255, 255, 0.05)', drawBorder: false },
        ticks: { color: '#64748b', font: { size: 10 } }
      },
      x: {
        grid: { display: false, drawBorder: false },
        ticks: { color: '#64748b', font: { size: 10 } }
      }
    }
  };

  function createBarChart(ctxId, type, labels, datasets, yMax) {
    const ctx = document.getElementById(ctxId);
    if (!ctx) return;
    if (researchChartsInstance[ctxId]) return;
    
    let options = JSON.parse(JSON.stringify(commonOptions));
    if (yMax) {
      options.scales.y.max = yMax;
      options.scales.y.min = 0;
    }
    if (ctxId === "chart-sensitivity") {
      options.scales.y.min = 89.5;
      options.scales.y.max = 94;
      options.scales.y.title = {
        display: true,
        text: "Recall (%)",
        color: "#64748b",
        font: { size: 9 }
      };
      options.scales.y.ticks.stepSize = 1;
      options.scales.y.ticks.callback = value => `${Number(value).toFixed(0)}%`;
    }

    researchChartsInstance[ctxId] = new Chart(ctx, {
      type: type,
      data: { labels: labels, datasets: datasets },
      options: options
    });
  }

  // 1. Base vs RA Recall
  createBarChart('chart-base-c1-recall', 'bar', RESEARCH_CHART_DATA.base_vs_c1.labels, [
    { label: 'Base', data: RESEARCH_CHART_DATA.base_vs_c1.base_recall, backgroundColor: 'rgba(59, 130, 246, 0.8)' },
    { label: '+ RA', data: RESEARCH_CHART_DATA.base_vs_c1.c1_recall, backgroundColor: 'rgba(16, 185, 129, 0.8)' }
  ], 100);

  // 2. Base vs RA F1
  createBarChart('chart-base-c1-f1', 'bar', RESEARCH_CHART_DATA.base_vs_c1.labels, [
    { label: 'Base', data: RESEARCH_CHART_DATA.base_vs_c1.base_f1, backgroundColor: 'rgba(59, 130, 246, 0.8)' },
    { label: '+ RA', data: RESEARCH_CHART_DATA.base_vs_c1.c1_f1, backgroundColor: 'rgba(139, 92, 246, 0.8)' }
  ], 100);

  // 3. Precision Change
  createBarChart('chart-prec-diff', 'bar', RESEARCH_CHART_DATA.base_vs_c1.labels, [
    { label: 'RA - Base Diff', data: RESEARCH_CHART_DATA.base_vs_c1.prec_diff, backgroundColor: 'rgba(239, 68, 68, 0.8)' }
  ], null);

  // 4. Sensitivity C1-C7
  createBarChart('chart-sensitivity', 'line', RESEARCH_CHART_DATA.sensitivity_recall.labels, [
    { label: 'AFP', data: RESEARCH_CHART_DATA.sensitivity_recall.afp, borderColor: 'rgba(59, 130, 246, 1)', backgroundColor: 'rgba(59, 130, 246, 1)', fill: false, tension: 0.1 },
    { label: 'Feature Squeezing (FS)', data: RESEARCH_CHART_DATA.sensitivity_recall.fs, borderColor: 'rgba(16, 185, 129, 1)', backgroundColor: 'rgba(16, 185, 129, 1)', fill: false, tension: 0.1 },
    { label: 'Randomized Smoothing (RS)', data: RESEARCH_CHART_DATA.sensitivity_recall.rs, borderColor: 'rgba(239, 68, 68, 1)', backgroundColor: 'rgba(239, 68, 68, 1)', fill: false, tension: 0.1 }
  ], null);

  renderPairedChangeChart();
}

function renderPairedChangeChart() {
  const canvas = document.getElementById("chart-paired-change");
  if (!canvas || researchChartsInstance["chart-paired-change"]) return;

  const colors = {
    precision: { normal: "#8b5cf6", hover: "#a78bfa" },
    recall: { normal: "#10b981", hover: "#34d399" },
    f1: { normal: "#3b82f6", hover: "#60a5fa" }
  };
  const datasets = [
    { key: "delta_prec", label: "Precision", color: colors.precision },
    { key: "delta_recall", label: "Recall", color: colors.recall },
    { key: "delta_f1", label: "F1 score", color: colors.f1 }
  ].map(metric => ({
    label: metric.label,
    data: STATIC_BENCHMARK_SUMMARY.map(row => Number.parseFloat(row[metric.key])),
    backgroundColor: metric.color.normal,
    hoverBackgroundColor: metric.color.hover,
    borderWidth: 0,
    hoverBorderWidth: 0,
    borderRadius: 3,
    barThickness: 18
  }));

  researchChartsInstance["chart-paired-change"] = new Chart(canvas, {
    type: "bar",
    data: {
      labels: STATIC_BENCHMARK_SUMMARY.map(row => row.defense),
      datasets
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "nearest", intersect: true },
      plugins: {
        legend: {
          position: "top",
          labels: {
            color: "#94a3b8",
            usePointStyle: true,
            boxWidth: 9,
            font: { size: 10 }
          }
        },
        tooltip: {
          callbacks: {
            label: context => `${context.dataset.label}: ${context.parsed.x > 0 ? "+" : ""}${context.parsed.x.toFixed(2)} pp`
          }
        }
      },
      scales: {
        x: {
          min: -1,
          max: 14,
          title: {
            display: true,
            text: "Change (percentage points)",
            color: "#64748b",
            font: { size: 10 }
          },
          grid: {
            color: context => context.tick.value === 0 ? "rgba(148, 163, 184, 0.8)" : "rgba(100, 116, 139, 0.15)"
          },
          ticks: {
            stepSize: 2,
            color: "#64748b",
            font: { size: 9 },
            callback: value => `${Number(value) > 0 ? "+" : ""}${Number(value).toFixed(0)}`
          }
        },
        y: {
          grid: { display: false },
          ticks: { color: "#64748b", font: { size: 11 } }
        }
      }
    }
  });
}
