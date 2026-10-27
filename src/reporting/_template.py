"""CSS / JS / HTML-шаблон отчёта (общий с mamba-vs-transformer)"""

_CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface-1: #fcfcfb;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
  --grid: #e1e0d9; --baseline: #c3c2b7; --border: rgba(11,11,11,0.10);
  --diff: rgba(42,120,214,0.08);
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a; --series-4: #eda100;
  --series-5: #e87ba4; --series-6: #008300; --series-7: #6250d6; --series-8: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
    --diff: rgba(57,135,229,0.14);
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
    --series-5: #d55181; --series-6: #008300; --series-7: #9085e9; --series-8: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #1a1a19;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
  --diff: rgba(57,135,229,0.14);
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
  --series-5: #d55181; --series-6: #008300; --series-7: #9085e9; --series-8: #e66767;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--text-primary);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 1120px; margin: 0 auto; padding: 32px 16px 64px; }
header h1 { font-size: 26px; line-height: 1.25; margin: 0 0 4px; font-weight: 650; }
header p { margin: 0; color: var(--muted); font-size: 13px; }
section {
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px;
  padding: 20px; margin-top: 20px;
}
h2 { font-size: 17px; margin: 0 0 12px; font-weight: 600; }
.note { color: var(--text-secondary); font-size: 13px; margin: -6px 0 12px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile { border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile-label { color: var(--text-secondary); font-size: 13px; }
.tile-value { font-size: 28px; font-weight: 650; line-height: 1.2; margin-top: 2px; }
.tile-sub { color: var(--muted); font-size: 12px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--text-secondary); font-weight: 500; font-size: 13px; white-space: normal; vertical-align: bottom; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.best { font-weight: 650; }
.best-mark { color: var(--text-secondary); font-size: 10px; vertical-align: 1px; }
tr.diff td { background: var(--diff); }
figure { margin: 0; min-width: 0; }
figcaption { color: var(--text-secondary); font-size: 13px; margin-bottom: 4px; }
.chart { width: 100%; height: 320px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }
details { margin-top: 8px; font-size: 13px; }
summary { cursor: pointer; color: var(--text-secondary); }
details table { margin-top: 8px; }
"""

_CHART_JS = """
<script>
(function () {
  if (!window.Plotly) {
    document.querySelectorAll('.chart').forEach(function (el) {
      el.innerHTML = '<p class="note">plotly.js не загрузился (нет интернета?) — данные в таблице ниже</p>';
      el.style.height = 'auto';
    });
    return;
  }
  function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function render(el) {
    var spec = JSON.parse(el.dataset.spec);
    var traces = spec.series.map(function (s) {
      return {
        type: 'scatter', mode: s.x.length > 1 ? 'lines' : 'markers', name: s.name, x: s.x, y: s.y,
        line: { width: 2, color: token('--series-' + s.slot), shape: 'linear' },
        marker: { size: 8, color: token('--series-' + s.slot), line: { width: 2, color: token('--surface-1') } },
        hovertemplate: '%{y:.4f}<extra>' + s.name + '</extra>'
      };
    });
    var axis = function (title) {
      return {
        title: { text: title, font: { size: 12, color: token('--text-secondary') } },
        gridcolor: token('--grid'), linecolor: token('--baseline'), zeroline: false,
        tickfont: { size: 11, color: token('--muted') }, automargin: true
      };
    };
    var layout = {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: token('--text-primary') },
      margin: { l: 8, r: 8, t: 8, b: 8 },
      xaxis: Object.assign(axis(spec.x_title), { showspikes: true, spikemode: 'across', spikethickness: 1, spikecolor: token('--baseline'), spikedash: 'solid' }),
      yaxis: Object.assign(axis(spec.y_title), spec.log_y ? { type: 'log' } : {}),
      hovermode: 'x unified',
      hoverlabel: { bgcolor: token('--surface-1'), bordercolor: token('--baseline'), font: { color: token('--text-primary') } },
      showlegend: traces.length > 1,
      legend: { orientation: 'h', x: 0, y: 1.08, font: { color: token('--text-secondary') } }
    };
    Plotly.react(el, traces, layout, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] });
  }
  function renderAll() { document.querySelectorAll('.chart').forEach(render); }
  renderAll();
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', renderAll);
  new MutationObserver(renderAll).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
</script>
"""

_TEMPLATE = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>""" + _CSS.replace("{", "{{").replace("}", "}}") + """</style>
{plotly_tag}
</head>
<body>
<main>
<header><h1>{title}</h1><p>Сгенерирован {generated}</p></header>
{body}
</main>
{chart_js}
</body>
</html>
"""
