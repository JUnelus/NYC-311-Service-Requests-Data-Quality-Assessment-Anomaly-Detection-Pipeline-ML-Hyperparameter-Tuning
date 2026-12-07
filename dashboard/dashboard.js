const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 2 });
const shortDate = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" });
const missingCategory = "(Missing)";
const views = [...document.querySelectorAll("[data-view]")];
let snapshot;

function csvRecords(text, requiredColumns) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  text = text.replace(/^\uFEFF/, "");

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && char === ",") {
      row.push(field);
      field = "";
    } else if (!quoted && (char === "\n" || char === "\r")) {
      row.push(field);
      if (row.some(Boolean)) rows.push(row);
      if (char === "\r" && text[index + 1] === "\n") index += 1;
      row = [];
      field = "";
    } else {
      field += char;
    }
  }

  if (quoted) throw new Error("Unclosed quoted field");
  row.push(field);
  if (row.some(Boolean)) rows.push(row);
  const [header = [], ...records] = rows;
  if (!requiredColumns.every((column) => header.includes(column))) {
    throw new Error("Unexpected CSV columns");
  }

  return records.map((values) => {
    if (values.length !== header.length) throw new Error("Unexpected CSV row length");
    return Object.fromEntries(header.map((key, index) => [key, values[index]]));
  });
}

async function readArtifact(file, parse) {
  const response = await fetch(new URL(`../data/${file}`, import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`${file} returned HTTP ${response.status}`);
  return parse(await response.text());
}

function category(value) {
  return value.trim() || missingCategory;
}

function makeElement(tag, value) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  return element;
}

function makeRow(values, headingIndex = 0) {
  const row = makeElement("tr");
  values.forEach((value, index) => {
    const cell = makeElement(index === headingIndex ? "th" : "td", value);
    if (index === headingIndex) cell.scope = "row";
    row.append(cell);
  });
  return row;
}

function populateSelect(id, values) {
  const select = byId(id);
  const label = select.options[0].cloneNode(true);
  const options = [...new Set(values)].sort((a, b) => a.localeCompare(b));
  select.replaceChildren(label, ...options.map((value) => new Option(value, value)));
}

function countsBy(rows, field) {
  const counts = new Map();
  for (const row of rows) {
    const label = category(row[field]);
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

function renderBars(id, counts) {
  const max = counts[0]?.[1] || 1;
  const items = counts.map(([label, count]) => {
    const item = makeElement("li");
    const track = makeElement("span");
    const fill = makeElement("span");
    track.className = "bar-track";
    track.setAttribute("aria-hidden", "true");
    fill.className = "bar-fill";
    fill.style.setProperty("--share", count / max);
    track.append(fill);
    item.append(makeElement("span", label), track, makeElement("strong", number.format(count)));
    return item;
  });
  byId(id).replaceChildren(...items);
}

function renderHours(rows) {
  const counts = Array(24).fill(0);
  for (const row of rows) {
    const match = /^\d{4}-\d{2}-\d{2}T(\d{2}):/.exec(row.created_date);
    if (match && Number(match[1]) < counts.length) counts[Number(match[1])] += 1;
  }

  const max = Math.max(1, ...counts);
  const items = counts.map((count, hour) => {
    const item = makeElement("li");
    const bar = makeElement("i");
    const time = `${String(hour).padStart(2, "0")}:00`;
    const label = `${time} · ${number.format(count)} requests`;
    item.tabIndex = 0;
    item.dataset.label = label;
    item.setAttribute("aria-label", label);
    bar.setAttribute("aria-hidden", "true");
    bar.style.setProperty("--share", count / max);
    item.append(bar);
    if (hour % 6 === 0) item.append(makeElement("small", time));
    return item;
  });
  byId("hourly-chart").replaceChildren(...items);
}

function renderQuality(quality) {
  byId("quality-summary").textContent =
    `Full snapshot · ${number.format(quality.row_count)} rows · ${quality.column_count} fields · ${number.format(quality.duplicate_rows)} duplicate rows`;
  const fields = [...quality.columns].sort(
    (a, b) => quality.missing_values[b] - quality.missing_values[a] || a.localeCompare(b),
  );
  byId("quality-rows").replaceChildren(...fields.map((field) => makeRow([
    field,
    quality.dtypes[field],
    number.format(quality.missing_values[field]),
    percent.format(quality.missing_pct[field] / 100),
  ])));
}

function renderTuning(runs, best) {
  const selected = best.best_params;
  byId("tuning-summary").textContent = `${runs.length} runs · Selected: ${selected.n_estimators} trees, ${selected.max_samples} max samples, ${percent.format(selected.contamination)} contamination`;
  const ranked = [...runs].sort((a, b) => b.score_gap_p50_p01 - a.score_gap_p50_p01);
  byId("tuning-rows").replaceChildren(...ranked.map((run, index) => makeRow([
    index + 1,
    run.n_estimators,
    run.max_samples,
    percent.format(Number(run.contamination)),
    Number(run.score_gap_p50_p01).toFixed(5),
    percent.format(Number(run.predicted_anomaly_rate)),
  ])));
}

function filteredRequests() {
  const borough = byId("borough").value;
  const complaint = byId("complaint").value;
  const start = byId("start").value;
  const end = byId("end").value;
  return snapshot.requests.filter((row) => {
    const day = row.created_date.slice(0, 10);
    return (!borough || category(row.borough) === borough)
      && (!complaint || category(row.complaint_type) === complaint)
      && (!start || day >= start)
      && (!end || (day && day <= end));
  });
}

function renderFilteredViews() {
  const rows = filteredRequests();
  const flagged = rows.filter((row) => snapshot.anomalyScores.has(row.unique_key));
  const closed = rows.filter((row) => row.closed_date.trim()).length;
  const share = (count) => rows.length ? percent.format(count / rows.length) : "—";
  byId("request-count").textContent = number.format(rows.length);
  byId("closed-rate").textContent = share(closed);
  byId("flagged-count").textContent = number.format(flagged.length);
  byId("flagged-rate").textContent = share(flagged.length);

  const { value: start } = byId("start");
  const { value: end } = byId("end");
  const invalidRange = start && end && start > end;
  byId("start").setAttribute("aria-invalid", String(Boolean(invalidRange)));
  byId("end").setAttribute("aria-invalid", String(Boolean(invalidRange)));
  const emptyMessage = invalidRange ? "The start date must be on or before the end date." : "No requests match these filters.";

  byId("filter-status").textContent = rows.length
    ? `Showing ${number.format(rows.length)} of ${number.format(snapshot.requests.length)} requests in the snapshot`
    : emptyMessage;
  byId("overview-charts").hidden = !rows.length;
  if (rows.length) {
    renderHours(rows);
    renderBars("borough-chart", countsBy(rows, "borough"));
    renderBars("complaint-chart", countsBy(rows, "complaint_type").slice(0, 10));
  }

  const scoreFor = (row) => snapshot.anomalyScores.get(row.unique_key);
  const newestFirst = byId("anomaly-sort").value === "newest";
  flagged.sort((a, b) => newestFirst
    ? b.created_date.localeCompare(a.created_date) || scoreFor(a) - scoreFor(b)
    : scoreFor(a) - scoreFor(b));
  byId("anomaly-summary").textContent = flagged.length
    ? `${number.format(flagged.length)} flagged in ${number.format(rows.length)} matching requests`
    : rows.length ? "No requests in this selection were flagged." : emptyMessage;
  byId("anomaly-rows").replaceChildren(...flagged.map((row) => makeRow([
    row.unique_key,
    row.created_date.replace("T", " ").slice(0, 16) || "—",
    category(row.borough),
    category(row.complaint_type),
    row.agency || "—",
    scoreFor(row).toFixed(6),
  ])));
}

function showView(activeButton) {
  views.forEach((button) => {
    const active = button === activeButton;
    button.setAttribute("aria-pressed", String(active));
    byId(button.dataset.view).hidden = !active;
  });
  byId("filters").hidden = !["overview", "anomalies"].includes(activeButton.dataset.view);
}

async function loadDashboard() {
  const status = byId("load-status");
  status.hidden = false;
  status.textContent = "Loading the pipeline snapshot…";
  byId("retry").hidden = true;
  try {
    const [requests, anomalies, quality, runs, best] = await Promise.all([
      readArtifact("nyc311_sample.csv", (text) => csvRecords(text, [
        "unique_key", "created_date", "closed_date", "agency", "complaint_type", "borough",
      ])),
      readArtifact("nyc311_anomalies.csv", (text) => csvRecords(text, ["unique_key", "anomaly_score"])),
      readArtifact("nyc311_quality_report.json", JSON.parse),
      readArtifact("hyperparam_search_results.csv", (text) => csvRecords(text, [
        "n_estimators", "max_samples", "contamination", "score_gap_p50_p01", "predicted_anomaly_rate",
      ])),
      readArtifact("nyc311_best_hyperparams.json", JSON.parse),
    ]);
    snapshot = {
      requests,
      anomalyScores: new Map(anomalies.map((row) => [row.unique_key, Number(row.anomaly_score)])),
    };
    populateSelect("borough", requests.map((row) => category(row.borough)));
    populateSelect("complaint", requests.map((row) => category(row.complaint_type)));
    renderQuality(quality);
    renderTuning(runs, best);
    renderFilteredViews();

    const days = requests.map((row) => row.created_date.slice(0, 10))
      .filter((day) => /^\d{4}-\d{2}-\d{2}$/.test(day) && Number.isFinite(Date.parse(day)))
      .sort();
    if (days.length) {
      const first = shortDate.format(new Date(days[0]));
      const last = shortDate.format(new Date(days.at(-1)));
      byId("coverage").textContent = `Snapshot · ${first === last ? first : `${first} – ${last}`}`;
      byId("coverage").hidden = false;
    }
    byId("dashboard").hidden = false;
    status.hidden = true;
  } catch (error) {
    console.error("Could not load NYC 311 pipeline artifacts", error);
    status.textContent = "The pipeline snapshot could not be loaded. Serve the repository root over HTTP and check that the data files are available.";
    byId("retry").hidden = false;
  }
}

views.forEach((button) => button.addEventListener("click", () => showView(button)));
byId("filters").addEventListener("change", renderFilteredViews);
byId("filters").addEventListener("submit", (event) => event.preventDefault());
byId("filters").addEventListener("reset", () => requestAnimationFrame(renderFilteredViews));
byId("anomaly-sort").addEventListener("change", renderFilteredViews);
byId("retry").addEventListener("click", loadDashboard);

loadDashboard();
