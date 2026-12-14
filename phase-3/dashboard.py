"""Render a self-contained experiment dashboard from the Phase 3 run log."""

import json


def write_dashboard(path, log):
    payload = json.dumps(log, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(HTML.replace("<!-- RUN_DATA -->", payload), encoding="utf-8")


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PostgreSQL index advisor experiment logs</title>
<style>
  :root { color-scheme: light; --ink:#192a39; --muted:#4f6372; --line:#d8e0e6; --blue:#1a5185; }
  * { box-sizing:border-box; }
  body { margin:0; color:var(--ink); background:#f4f7f9; font:16px/1.5 system-ui,sans-serif; }
  main { width:min(1050px, 100% - 32px); margin:42px auto 60px; }
  h1 { font-size:clamp(1.65rem,4vw,2.35rem); line-height:1.18; letter-spacing:-.025em; margin:0; }
  h2 { font-size:1.24rem; margin:0 0 .7rem; }
  p { margin:.6rem 0; }
  header p, .note { color:var(--muted); }
  section { margin-top:22px; padding:20px; background:white; border:1px solid var(--line); border-radius:10px; }
  .scroll { overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; white-space:nowrap; }
  th,td { border-bottom:1px solid var(--line); padding:8px 10px; text-align:right; }
  th:first-child,td:first-child { text-align:left; }
  th { background:#edf3f7; font-size:.87rem; }
  td { font-size:.93rem; }
  select { max-width:100%; font:inherit; padding:6px 8px; color:inherit; background:#fff; border:1px solid #8f9eaa; border-radius:4px; }
  label { display:inline-block; margin-right:8px; font-weight:600; }
  svg { display:block; width:100%; height:auto; max-height:360px; margin-top:12px; }
  .note { font-size:.9rem; }
</style>
<main>
  <header>
    <h1>PostgreSQL index advisor experiment logs</h1>
    <p>Phase 3 · 432 development decisions · five scenario-grouped validation folds</p>
  </header>
  <section aria-labelledby="fixed-heading">
    <h2 id="fixed-heading">Fixed-setting comparisons</h2>
    <div class="scroll"><table>
      <thead><tr><th scope="col">Training method</th><th scope="col">Validation macro-F1</th>
        <th scope="col">Validation regret</th><th scope="col">Legacy shift macro-F1</th>
        <th scope="col">Legacy shift regret</th></tr></thead><tbody id="fixed"></tbody>
    </table></div>
    <p class="note">Mean cost regret uses the normalized database cost score. Lower is better.</p>
  </section>
  <section aria-labelledby="curves-heading">
    <h2 id="curves-heading">Training history</h2>
    <label for="run">Run</label><select id="run"></select>
    <p class="note" id="settings"></p>
    <svg id="chart" viewBox="0 0 920 310" role="img" aria-labelledby="chart-title"></svg>
    <p class="note">Validation loss uses unweighted hard labels for every run. Training loss follows the selected method's objective. Fold averages are weighted by the number of rows in the corresponding partition.</p>
  </section>
  <section aria-labelledby="sweep-heading">
    <h2 id="sweep-heading">Exploratory sweep on development folds</h2>
    <div class="scroll"><table>
      <thead><tr><th scope="col">Weighted soft labels</th><th scope="col">Hidden units</th>
        <th scope="col">Learning rate</th><th scope="col">Validation macro-F1</th>
        <th scope="col">Validation regret</th></tr></thead><tbody id="sweep"></tbody>
    </table></div>
    <p class="note">The fixed 16-unit, 0.03 setting anchors the four-way comparison. The exploratory grid was scored on the development folds only.</p>
  </section>
</main>
<script id="data" type="application/json"><!-- RUN_DATA --></script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const fixed = data.runs.filter(run => run.fixed_comparison);
const sweep = data.runs.filter(run => run.soft_targets && run.confidence_weighting)
  .sort((a, b) => a.grouped_validation.mean_cost_regret - b.grouped_validation.mean_cost_regret);
const f1 = metrics => metrics.classification_report["macro avg"]["f1-score"].toFixed(3);
const regret = metrics => metrics.mean_cost_regret.toFixed(6);
function addRow(id, values) {
  const row = document.getElementById(id).insertRow();
  values.forEach(value => { row.insertCell().textContent = value; });
}
fixed.forEach(run => addRow("fixed", [run.name, f1(run.grouped_validation),
  regret(run.grouped_validation), f1(run.legacy_shifted), regret(run.legacy_shifted)]));
sweep.forEach(run => addRow("sweep", [run.fixed_comparison ? "Fixed setting" : "Grid setting",
  run.settings.hidden_units, run.settings.learning_rate, f1(run.grouped_validation),
  regret(run.grouped_validation)]));
const picker = document.getElementById("run");
data.runs.forEach((run, index) => picker.add(new Option(run.name, index)));
picker.value = "3";
const chart = document.getElementById("chart");
function draw(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  if (text !== undefined) node.textContent = text;
  chart.append(node);
}
function drawHistory() {
  const run = data.runs[Number(picker.value)];
  const {hidden_units, epochs, learning_rate, seed} = run.settings;
  document.getElementById("settings").textContent =
    `${hidden_units} hidden units · learning rate ${learning_rate} · ${epochs} epochs · seed ${seed}`;
  const history = run.fold_history;
  const series = history[0].checkpoints.map(([epoch], i) => [epoch, ...[
    [1,"fit_decisions"], [2,"validation_decisions"]
  ].map(([column, count]) =>
    history.reduce((sum, fold) => sum + fold[count] * fold.checkpoints[i][column], 0)
    / history.reduce((sum, fold) => sum + fold[count], 0)
  )]);
  const ceiling = Math.ceil(Math.max(...series.flatMap(row => row.slice(1))) * 5) / 5;
  const x = epoch => 62 + epoch / epochs * 833;
  const y = loss => 237 - loss / ceiling * 191;
  chart.replaceChildren();
  draw("title", {id:"chart-title"}, `Training and validation binary cross-entropy for ${run.name}`);
  draw("text", {x:6,y:18,fill:"#4f6372","font-size":14}, "Binary cross-entropy");
  for (let i=0; i<=4; i++) {
    const loss = ceiling * i / 4;
    draw("line", {x1:62,x2:895,y1:y(loss),y2:y(loss),stroke:"#d8e0e6"});
    draw("text",{x:51,y:y(loss)+4,"text-anchor":"end",fill:"#4f6372","font-size":13},loss.toFixed(2));
  }
  for (let i=0; i<=6; i++) {
    const epoch = epochs * i / 6;
    draw("text",{x:x(epoch),y:257,"text-anchor":"middle",fill:"#4f6372","font-size":13},epoch);
  }
  draw("text",{x:478,y:282,"text-anchor":"middle",fill:"#4f6372","font-size":14},"Epoch");
  [[1,"#1a5185","Training objective",645],[2,"#a04420","Validation hard-label loss",752]].forEach(
    ([column,color,label,left]) => {
      draw("polyline",{points:series.map(row => `${x(row[0])},${y(row[column])}`).join(" "),
        fill:"none",stroke:color,"stroke-width":2.8,"stroke-dasharray":column === 2 ? "7 4" : "none"});
      draw("text",{x:left,y:18,fill:color,"font-size":13},label);
    });
}
picker.addEventListener("change", drawHistory);
drawHistory();
</script>
</html>
"""
