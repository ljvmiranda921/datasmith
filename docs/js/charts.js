(function () {
  const BLUE = "#254eff", CREAM = "#f8ecda", INK = "#1a1a1a", GRAY = "#9c9591";
  const FONT = { family: "Arial, Helvetica, sans-serif", color: INK, size: 13 };
  const CONFIG = { displayModeBar: false, responsive: true };

  function layout(yTitle, stacked, nHigh, yRange) {
    const lay = {
      margin: { l: 52, r: 16, t: 12, b: 44 },
      font: FONT,
      paper_bgcolor: "#fff",
      plot_bgcolor: "#fff",
      barmode: stacked ? "stack" : "group",
      bargap: 0.28,
      legend: { orientation: "h", y: 1.14, x: 0 },
      yaxis: { title: yTitle, gridcolor: "#eee", zerolinecolor: "#ddd" },
      xaxis: { tickfont: { size: 12 } },
    };
    if (yRange) lay.yaxis.range = yRange;
    if (nHigh) {
      lay.shapes = [{ type: "line", x0: nHigh - 0.5, x1: nHigh - 0.5, y0: 0, y1: 1, yref: "paper", line: { color: INK, width: 1, dash: "dot" } }];
    }
    return lay;
  }

  const bar = (x, y, name, color) => ({ x, y, name, type: "bar", marker: { color, line: { color: INK, width: 1 } } });
  const label = (c) => c.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());

  function toolUse(d) {
    const color = { Web: BLUE, Linguistic: CREAM, Expert: GRAY };
    const traces = d.families.map((f) => bar(d.languages, d[f], f, color[f]));
    Plotly.newPlot("chart-tooluse", traces, layout("Avg tool calls / dialogue", true, d.n_high), CONFIG);
  }

  function trajQuality(d) {
    const color = { evidence_groundedness: BLUE, information_density: GRAY, research_efficiency: CREAM };
    const traces = d.criteria.map((c) => bar(d.languages, d[c], label(c), color[c]));
    Plotly.newPlot("chart-traj", traces, layout("Judge score (1 to 5)", false, 0, [0, 5]), CONFIG);
  }

  fetch("assets/data/charts.json").then((r) => r.json()).then((d) => {
    toolUse(d.tool_use);
    trajQuality(d.traj_quality);
  });
})();
