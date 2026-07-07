(function () {
  const BLUE = "#254eff", CREAM = "#f8ecda", INK = "#1a1a1a", GRAY = "#9c9591";
  const FONT = { family: "Arial, Helvetica, sans-serif", color: INK, size: 13 };
  const CONFIG = { displayModeBar: false, responsive: true };
  let charts = null;

  function layout(yTitle, stacked, nHigh) {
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
    if (nHigh) {
      lay.shapes = [{ type: "line", x0: nHigh - 0.5, x1: nHigh - 0.5, y0: 0, y1: 1, yref: "paper", line: { color: INK, width: 1, dash: "dot" } }];
    }
    return lay;
  }

  const bar = (x, y, name, color) => ({ x, y, name, type: "bar", marker: { color, line: { color: INK, width: 1 } } });

  function perLanguage() {
    const d = charts.per_language;
    Plotly.newPlot("chart-mount", [
      bar(d.languages, d.base, "Base (no SFT)", GRAY),
      bar(d.languages, d.datasmith, "DataSmith (ours)", BLUE),
    ], layout("Accuracy", false, d.n_high), CONFIG);
  }

  function benchmarks() {
    const d = charts.benchmarks;
    Plotly.newPlot("chart-mount", [
      bar(d.names, d.base, "Base (no SFT)", GRAY),
      bar(d.names, d.datasmith, "DataSmith (ours)", BLUE),
    ], layout("Accuracy", false, 0), CONFIG);
  }

  function toolUse() {
    const d = charts.tool_use;
    const color = { Web: BLUE, Linguistic: CREAM, Expert: GRAY };
    const traces = d.families.map((f) => bar(d.languages, d[f], f, color[f]));
    Plotly.newPlot("chart-mount", traces, layout("Avg tool calls / dialogue", true, d.n_high), CONFIG);
  }

  function label(c) {
    return c.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
  }

  function trajQuality() {
    const d = charts.traj_quality;
    const color = { evidence_groundedness: BLUE, information_density: GRAY, research_efficiency: CREAM };
    const traces = d.criteria.map((c) => bar(d.languages, d[c], label(c), color[c]));
    const lay = layout("Judge score (1 to 5)", false, 0);
    lay.yaxis.range = [0, 5];
    Plotly.newPlot("chart-mount", traces, lay, CONFIG);
  }

  const RENDER = { "per-language": perLanguage, "benchmarks": benchmarks, "tool-use": toolUse, "traj-quality": trajQuality };
  const CAPTIONS = {
    "per-language": "Accuracy of a 12B student model fine-tuned on each method's data, averaged over Global MMLU, Global PIQA, and CulturalBench. The dotted line separates high-resource (left) from low- to mid-resource (right) languages.",
    "benchmarks": "Macro-average accuracy per benchmark, base model vs DataSmith.",
    "tool-use": "Average tool calls per dialogue by family. Low-resource languages (right of the dotted line) lean more on Linguistic and Expert tools.",
    "traj-quality": "LLM-judge scores of the teacher's research trajectory across three criteria, per language.",
  };

  function select(tab) {
    document.querySelectorAll("#chart-tabs .btn").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tab));
    document.getElementById("chart-caption").textContent = CAPTIONS[tab];
    RENDER[tab]();
  }

  fetch("assets/data/charts.json").then((r) => r.json()).then((d) => {
    charts = d;
    document.querySelectorAll("#chart-tabs .btn").forEach((b) => b.addEventListener("click", () => select(b.dataset.tab)));
    select("per-language");
  });
})();
