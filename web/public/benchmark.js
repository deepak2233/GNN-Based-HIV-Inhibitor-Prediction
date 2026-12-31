const pct = (v) => (v * 100).toFixed(1) + "%";
const fmt = (n) => n.toLocaleString("en-US");
const num = (v) => v.toFixed(3);
const tags = { morgan: "Morgan + logistic", graph: "Bond-aware GNN" };
const line = (series, color) =>
  `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${series.map(([x, y]) => [50 + 410 * x, 222 - 198 * y].join(",")).join(" ")}"/>`;
function plot(t) {
  let axes = "";
  for (const x of [0, 0.25, 0.5, 0.75, 1]) {
    axes += `<path d="M50 ${222 - x * 198}h410M${50 + x * 410} 24v198" stroke="#e2eaee" fill="none"/><text x="${50 + x * 410}" y="242" text-anchor="middle">${x}</text><text x="40" y="${226 - x * 198}" text-anchor="end">${x}</text>`;
  }
  return `<svg class="chart" viewBox="0 0 480 270" role="img" aria-label="Precision versus recall on the test split" font-size="12" fill="#58697d">${axes}<text x="255" y="265" text-anchor="middle">Recall</text><text x="5" y="12">Precision</text>
 <path d="M50 ${222 - (t.positives / t.n) * 198}h410" stroke="#798592" stroke-dasharray="4 3"/>
 ${line(t.graph.pr, "#6375cf")}${line(t.morgan.pr, "#008571")}</svg>
 <div class="chart-key"><span><i class="dot" style="--mark:#008571"></i>Morgan</span><span><i class="dot" style="--mark:#6375cf"></i>GNN</span>Dashed line · prevalence ${pct(t.positives / t.n)}</div>`;
}
function table(rows) {
  return `<div class="table"><table>${rows.map((row, i) => "<tr>" + row.map((v) => (i ? "<td>" + v + "</td>" : "<th>" + v + "</th>")).join("") + "</tr>").join("")}</table></div>`;
}
export function benchmark(report, diagnostics) {
  const a = report.audit,
    t = report.test,
    g = report.generation,
    m = t[report.primary],
    cm = m.confusion;
  const metrics = [
    ["Average precision", "ap"],
    ["ROC AUC", "roc_auc"],
    ["Precision", "precision"],
    ["Recall", "recall"],
    ["F1", "f1"],
    ["Brier score", "brier"],
    ["Decision threshold", "threshold"],
  ];
  document.getElementById("benchmark").innerHTML =
    `<div class="panel compact"><div class="controls"><h2>Held-out performance</h2><a href="/atlas.json" download>Download report ↓</a></div>
 <p>${tags[report.primary]} was selected on validation average precision before test scoring. At its fixed threshold, it found <strong>${cm[1][1]} of ${t.positives} positives</strong> and missed ${cm[1][0]}. These aggregate results include all ${fmt(t.n)} test structures before abstention.</p></div>
 <div class="columns">
 <div class="panel compact"><h2>Precision and recall</h2><p>Each point corresponds to a score threshold. The dashed line shows the positive fraction of this test set.</p>${plot(t)}</div>
 <div class="panel compact"><h2>Model comparison</h2>${table([["Metric", "Morgan", "GNN"], ...metrics.map(([name, k]) => [name, num(t.morgan[k]), num(t.graph[k])])])}
 <p>Paired 95% interval for the difference in average precision, Morgan minus GNN, from ${t.ap_ci.draws} scaffold resamples was ${t.ap_ci.difference.map(num).join(" to ")}.</p></div></div>
 <div class="columns"><div class="panel compact"><h2>Data audit</h2><p>${fmt(a.retained)} of ${fmt(a.rows)} rows passed curation. Each of the ${fmt(a.scaffolds)} scaffold groups occurs in a single partition.</p>
 ${table([["Partition", "Rows", "Positives", "Scaffolds"], ...["train", "validation", "calibration", "test"].map((k) => [k, fmt(a.parts[k].n), a.parts[k].positive, fmt(a.parts[k].groups)])])}
 <p>Curation excluded ${fmt(a.rows - a.retained)} rows, including ${fmt(a.raw_labels["1"] - Object.values(a.parts).reduce((n, p) => n + p.positive, 0))} positives. This filtered split cannot be compared directly with the official OGB leaderboard.</p></div>
 <div class="panel compact"><h2>Coverage and limitations</h2><p>The service withholds supported class decisions below ${num(report.min_similarity)} Tanimoto similarity to a sample of ${fmt(report.reference_size)} training structures, except for exact training matches. The trained model still returns a tentative threshold estimate for supported input structures; its reliability outside coverage has not been established.</p>
 <p>On the test set that leaves ${fmt(t.covered)} coverage-gated decisions and ${t.n - t.covered} abstentions. ${t.positives - t.covered_positives} positives fell outside coverage. A similarity cutoff cannot guarantee reliable predictions.</p>
 <h3>What the labels mean</h3><p>The benchmark combines active and moderately active screen labels. It cannot establish binding target, clinical benefit, dosing or safety.</p></div></div>
 <div class="panel compact"><h2>Generative evaluation</h2><p>Seed ${g.seed} produced ${g.unique} distinct accepted structures from ${g.attempts} attempts. ${pct(g.unseen_rate)} were absent from classifier training. Pairwise Morgan diversity averaged ${num(g.diversity)}. These are structural checks only.</p>
 <h3>How closely does the generator match training structures?</h3>
 <p>Both samples contain ${diagnostics.generated.n} structures. The reference is an equal-sized, seeded draw from the eligible training corpus. Large rings have more than eight atoms.</p>
 ${table([
   ["Property", "Generated", "Reference"],
   [
     "Large rings",
     pct(diagnostics.generated.large_ring_fraction),
     pct(diagnostics.reference.large_ring_fraction),
   ],
   [
     "No rings",
     pct(diagnostics.generated.acyclic_fraction),
     pct(diagnostics.reference.acyclic_fraction),
   ],
   [
     "Distinct scaffolds",
     diagnostics.generated.distinct_scaffolds,
     diagnostics.reference.distinct_scaffolds,
   ],
   [
     "Median mass (Da)",
     diagnostics.properties.molecular_weight.generated_median.toFixed(1),
     diagnostics.properties.molecular_weight.reference_median.toFixed(1),
   ],
 ])}</div>`;
}
