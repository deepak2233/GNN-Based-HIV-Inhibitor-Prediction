import { view } from "./viewer.js";
import { icon } from "./icons.js";
import { benchmark } from "./benchmark.js";
const $ = (id) => document.getElementById(id),
  text = (id, s) => ($(id).textContent = s);
const names = {
  predict: "HIV inhibitor prediction",
  generate: "Structure generator",
  batch: "Batch screening",
  benchmark: "Model benchmark",
};
const model = { morgan: "Morgan + logistic regression", graph: "Bond-aware GNN" };
const pct = (x) => (100 * x).toFixed(2) + "%";
const messages = {
  empty: "Missing structure",
  invalid_smiles: "Invalid SMILES",
  invalid_text: "Only a single SMILES is accepted. Remove spaces, names or annotations.",
  atom_count: "Requires 2–100 heavy atoms and at least one bond",
  atom_state: "Unsupported charge, isotope, atom mapping or radical",
  element: "Unsupported element",
  multiple_fragments: "Mixtures and salts are outside the model scope",
  too_long: "Limit each structure to 512 characters",
  bond: "Unsupported bond",
  busy: "The service is busy. Retry shortly.",
  request_too_large: "Request exceeds 24 KiB",
  invalid_request: "Check the input format and row limit.",
};
let state,
  examples,
  requestId = 0,
  active;
function error(s) {
  text("alert", s);
  $("alert").hidden = !s;
}
function stop() {
  requestId++;
  active?.abort();
  document.querySelectorAll("form button").forEach((b) => (b.disabled = false));
  document.querySelectorAll("form").forEach((f) => f.removeAttribute("aria-busy"));
  error("");
}
function route() {
  stop();
  const key = location.hash.slice(1);
  const page = Object.hasOwn(names, key) ? key : "predict";
  text("heading", names[page]);
  for (const id of Object.keys(names)) $(id).hidden = id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (page === "generate" && !$("draws").childElementCount && state) {
    const g = state.generation;
    $("draws").innerHTML =
      `<div class="panel compact"><h2>Generator benchmark</h2><p>The GRU learned from ${state.generator_training.accepted.toLocaleString("en-US")} structures. On a fixed run, ${g.unique} of ${g.attempts} attempts produced distinct accepted structures. Use Generate to sample a fresh batch with the seed above.</p></div>`;
  }
  window.scrollTo(0, 0);
}
async function run(form, payload, callback) {
  stop();
  const id = requestId;
  active = new AbortController();
  form.querySelectorAll("button").forEach((b) => (b.disabled = true));
  form.setAttribute("aria-busy", "true");
  const timer = setTimeout(() => active?.abort(), 30000);
  try {
    const response = await fetch("/api/lab", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: active.signal,
    });
    const data = await response.json();
    if (id !== requestId) return;
    if (!response.ok)
      throw Error(messages[data.error] || "The inference service is unavailable. Please retry.");
    if (data.id !== state?.id) throw Error("Release changed. Reload before continuing.");
    callback(data);
  } catch (e) {
    if (id === requestId)
      error(
        e.name === "AbortError"
          ? "Request timed out. Retry shortly."
          : e instanceof TypeError || e instanceof SyntaxError
            ? "Unable to reach the inference service. Cached examples and benchmarks are still available."
            : e.message,
      );
  } finally {
    clearTimeout(timer);
    if (id === requestId) {
      form.querySelectorAll("button").forEach((b) => (b.disabled = false));
      form.removeAttribute("aria-busy");
    }
  }
}
function decision(s, abstained = false) {
  if (abstained) {
    // Only display an explicit threshold estimate supplied by the inference
    // engine. Legacy responses without model_call retain their abstention.
    if (typeof s?.model_call !== "boolean")
      return { kind: "uncertain", label: "Inconclusive", short: "Inconclusive", detail: "Outside model coverage. No supported classification." };
    return {
      kind: "uncertain",
      label: s.model_call ? "Tentative: predicted HIV inhibitor" : "Tentative: predicted non-inhibitor",
      short: s.model_call ? "Tentative inhibitor" : "Tentative non-inhibitor",
      detail: "Outside model coverage. The trained model returned an estimate, but its reliability is unverified here. No supported classification; experimental activity is unknown.",
    };
  }
  if (typeof s?.call !== "boolean")
    return { kind: "uncertain", label: "Inconclusive", short: "Inconclusive", detail: "No supported classification was returned." };
  return s.call
    ? { kind: "positive", label: "Predicted HIV inhibitor", short: "Predicted inhibitor", detail: "Screen-positive prediction (CA or CM)." }
    : { kind: "negative", label: "Predicted non-inhibitor", short: "Predicted non-inhibitor", detail: "Screen-negative prediction (CI). A negative prediction can miss activity." };
}
function renderVerdict(row, primary) {
  const d = decision(row.scores[primary], row.abstained);
  const box = $("verdict");
  box.dataset.kind = d.kind;
  text("verdict-label", d.label);
  text("verdict-detail", d.detail);
  text("verdict-model", model[primary] + " · Primary model");
}
function result(row) {
  if (row.error) {
    $("result").hidden = true;
    error("No prediction. " + (messages[row.error] || "Unsupported structure"));
    return;
  }
  $("result").hidden = false;
  const name = Object.keys(examples).find((k) => examples[k].smiles === row.smiles);
  for (const btn of $("examples").querySelectorAll("button"))
    btn.classList.toggle("selected", btn.textContent === name);
  $("smi").value = row.smiles;
  const s = row.structure,
    u = state.primary,
    v = u === "morgan" ? "graph" : "morgan",
    a = row.scores[u],
    b = row.scores[v];
  renderVerdict(row, u);
  const comparison = decision(b, row.abstained);
  view(name || "Custom molecule", s);
  const note = row.training_match
    ? "Exact training match"
    : row.abstained
      ? "Outside coverage · tentative estimate only"
      : "Unseen · within reference coverage";
  $("score").innerHTML = `
  <div class="row"><h2>HIV screening score</h2><span class="tag">Primary model</span></div>
  <div><strong class="num">${(100 * a.score).toFixed(2)}<small>%</small></strong>
  <div class="sub">${model[u]} · Activity score</div>
  <div class="bar"><span style="width:${pct(a.score)}"></span><b style="left:${pct(a.threshold)}"></b></div>
  <div class="labels"><span>0%</span><b>Decision threshold ${pct(a.threshold)}</b><span>100%</span></div></div>
  <div class="compare">
    <div class="row"><span class="label"><i class="dot" style="--mark:#6375cf"></i> ${model[v]}</span><strong>${pct(b.score)}</strong></div>
    <div class="row sub"><span>Comparison threshold</span><span>${pct(b.threshold)}</span></div>
    <div class="comparison-decision" data-kind="${comparison.kind}">${comparison.short}</div>
  </div>
  <div class="support" title="Maximum Morgan Tanimoto similarity to a fixed sample of ${state.reference_size} training structures. The bottom 5% of validation similarities define the cutoff."><span class="label">${icon("info")}${note}</span><b>${row.similarity.toFixed(3)} / ${(row.similarity_threshold ?? state.min_similarity).toFixed(3)}</b></div>
  <p class="sub">Reference similarity / coverage cutoff. Similarity is not prediction confidence.</p>`;
  const stats = [
    ["Molecular weight", s.mass, "Da"],
    ["Crippen logP", s.logp, ""],
    ["Polar area", s.tpsa, "Å²"],
    ["H-bond donors", s.hbd, ""],
    ["H-bond acceptors", s.hba, ""],
    ["Rings", s.rings, ""],
  ];
  $("descriptors").innerHTML = stats
    .map(
      ([k, val, unit]) =>
        `<div class="stat"><span>${k}</span><strong>${val}<span class="unit">${unit}</span></strong></div>`,
    )
    .join("");
}
function resetInput() {
  stop();
  $("result").hidden = true;
  document.querySelectorAll("#examples button").forEach((b) => b.classList.remove("selected"));
}
$("smi").oninput = resetInput;
$("clear").onclick = () => {
  resetInput();
  $("smi").value = "";
  $("smi").focus();
};
$("single").onsubmit = (e) => {
  e.preventDefault();
  resetInput();
  run(e.currentTarget, { op: "predict", smiles: [$("smi").value] }, (data) => result(data.rows[0]));
};
function save(name, rows) {
  const escape = (value) => {
    let s = String(value ?? "");
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replaceAll('"', '""') + '"';
  };
  const blob = new Blob([rows.map((row) => row.map(escape).join(",")).join("\r\n")], {
    type: "text/csv;charset=utf-8",
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
$("sample").onsubmit = (e) => {
  e.preventDefault();
  $("draws").replaceChildren();
  run(e.currentTarget, { op: "generate", seed: Number($("seed").value) }, (data) => {
    const { rows, seed, attempts, counts } = data;
    $("draws").innerHTML =
      `<div class="controls"><h3>${rows.length} distinct results from ${attempts} draws · Seed ${seed}</h3><button class="outline">Export CSV</button></div><div class="cards"></div>`;
    $("draws").querySelector("button").onclick = () =>
      save("structures-" + seed + ".csv", [
        ["smiles", "training_match", "seed", "release"],
        ...rows.map((r) => [r.smiles, r.training_match, seed, state.id]),
      ]);
    if (!rows.length)
      document.querySelector(".cards").textContent =
        "No eligible structures for this seed. Change the seed and retry.";
    rows.forEach((r, i) => {
      const card = document.createElement("article");
      card.className = "panel card";
      card.innerHTML = `<div class="flex"><strong>Structure ${String(i + 1).padStart(2, "0")}</strong><span class="tag">${r.training_match ? "Training match" : "Unseen in training"}</span></div><img alt="Generated structure" src="data:image/svg+xml;base64,${r.structure.svg}"><code></code><div class="flex"><span class="sub">${r.structure.mass} Da · ${r.structure.rings} rings</span><button>Copy SMILES</button></div>`;
      card.querySelector("code").textContent = r.smiles;
      const copy = card.querySelector("button");
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(r.smiles);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Select the text above";
        }
      };
      document.querySelector(".cards").append(card);
    });
    const stats = document.createElement("p");
    stats.textContent = Object.entries(counts)
      .map(([k, v]) => k.replaceAll("_", " ") + ": " + v)
      .join("  ·  ");
    $("draws").append(stats);
  });
};
function csv(source) {
  const rows = [];
  let row = [],
    cell = "",
    quoted = false,
    closed = false;
  const s =
    source
      .replace(/^\uFEFF/, "")
      .replace(/\r\n?/g, "\n")
      .replace(/\n$/, "") + "\n";
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (quoted) {
      if (c === '"' && s[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (c === '"') {
        quoted = false;
        closed = true;
      } else cell += c;
    } else if (c === "," || c === "\n") {
      row.push(cell);
      cell = "";
      closed = false;
      if (c === "\n") {
        rows.push(row);
        row = [];
      }
    } else if (closed) throw Error("Malformed CSV field.");
    else if (c === '"' && !cell) quoted = true;
    else if (c === '"') throw Error("Unexpected quote.");
    else cell += c;
  }
  const headers = rows.shift()?.map((s) => s.trim().toLowerCase()) || [];
  const idx = headers.indexOf("smiles");
  if (
    quoted ||
    idx < 0 ||
    headers.lastIndexOf("smiles") !== idx ||
    !rows.length ||
    rows.length > 32 ||
    rows.some((r) => r.length !== headers.length || r[idx].includes("\n"))
  )
    throw Error("Expected one smiles column, consistent CSV fields and 1 to 32 rows.");
  return rows.map((r) => r[idx]);
}
function resetBatch() {
  stop();
  $("batch-results").replaceChildren();
}
$("file").onchange = async (e) => {
  resetBatch();
  const file = e.target.files[0];
  if (!file) return;
  try {
    if (file.size > 65536) throw Error("CSV must be 64 KiB or smaller.");
    $("lines").value = csv(await file.text()).join("\n");
  } catch (exc) {
    $("lines").value = "";
    error(exc.message);
  } finally {
    e.target.value = "";
  }
};
$("fill").onclick = () => {
  resetBatch();
  $("lines").value = Object.values(examples)
    .map((x) => x.smiles)
    .join("\n");
};
$("lines").oninput = resetBatch;
$("multi").onsubmit = (e) => {
  e.preventDefault();
  resetBatch();
  const smiles = $("lines").value.split("\n");
  if (smiles.length > 32) {
    error("Use up to 32 rows per request.");
    return;
  }
  run(e.currentTarget, { op: "predict", smiles }, (data) => {
    const heads = [
      "Row",
      "Canonical SMILES",
      "Morgan score",
      "GNN score",
      "Primary decision",
      "Model estimate",
      "Coverage",
      "Training match",
      "Reference similarity",
      "Coverage cutoff",
    ];
    const values = data.rows.map((r, i) =>
      r.error
        ? [i + 1, "", "", "", messages[r.error] || r.error, "", "", "", "", ""]
        : [
            i + 1,
            r.smiles,
            pct(r.scores.morgan.score),
            pct(r.scores.graph.score),
            r.abstained ? "Inconclusive" : decision(r.scores[data.primary]).short,
            decision(r.scores[data.primary], r.abstained).short,
            r.abstained ? "Outside coverage" : (r.training_match ? "Training match" : "Within reference"),
            r.training_match ? "Yes" : "No",
            r.similarity.toFixed(3),
            (r.similarity_threshold ?? state.min_similarity).toFixed(3),
          ],
    );
    $("batch-results").innerHTML =
      `<div class="controls"><h3>${values.length} rows · ${data.rows.filter((r) => r.error).length} errors · ${data.rows.filter((r) => r.abstained).length} outside coverage</h3><button class="outline">Export CSV</button></div><div class="panel table"><table></table></div>`;
    const table = $("batch-results").querySelector("table");
    for (const row of [heads, ...values]) {
      const tr = table.insertRow();
      row.forEach((v, i) => {
        const td = document.createElement(row === heads ? "th" : "td");
        tr.append(td);
        const cell = i === 1 && row !== heads ? td.appendChild(document.createElement("code")) : td;
        cell.textContent = v;
      });
    }
    $("batch-results").querySelector("button").onclick = () =>
      save("screen-" + state.id + ".csv", [heads, ...values]);
  });
};
async function init() {
  const data = await (await fetch("/atlas.json", { cache: "no-cache" })).json();
  state = data.report;
  examples = data.examples;
  for (const name of Object.keys(examples)) {
    const button = document.createElement("button");
    button.textContent = name;
    button.type = "button";
    button.onclick = () => {
      stop();
      result(examples[name]);
    };
    $("examples").append(button);
  }
  text("version", "Release " + state.id);
  benchmark(state, data.diagnostics);
  result(examples.Caffeine);
  route();
  window.addEventListener("hashchange", route);
  try {
    const reply = await (await fetch("/api/lab", { signal: AbortSignal.timeout(20000) })).json();
    if (reply.id !== state.id || reply.status !== "ready") throw Error();
    text("status", "Models ready");
    $("status").className = "ready";
  } catch {
    text("status", "Offline examples");
  }
}
init().catch(() => {
  text("status", "Unavailable");
  error("Unable to load the release. Refresh to retry.");
});
