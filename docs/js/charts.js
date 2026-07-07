(function () {
  const BLUE = "#254eff", CREAM = "#f8ecda", INK = "#1a1a1a", GRAY = "#9c9591";
  const TURN_LABEL_MIN = 15;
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

    const totals = d.languages.map((_, i) => d.families.reduce((acc, fam) => acc + d[fam][i], 0));
    const avg = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const highAvg = avg(totals.slice(0, d.n_high));
    const lowAvg = avg(totals.slice(d.n_high));
    const note = document.getElementById("tooluse-avg-note");
    if (note) note.innerHTML = `<strong>Average tool calls per dialogue:</strong> High-resource ${highAvg.toFixed(1)}; low- to mid-resource ${lowAvg.toFixed(1)}.`;
  }

  function toolUseTurns(d) {
    const steps = d.steps.map((s) => `Step ${s}`);
    const tierPanel = (tier, x) => ({
      x,
      y: 1,
      xref: "paper",
      yref: "paper",
      text: `<b>${tier}</b>`,
      showarrow: false,
      font: { family: FONT.family, size: 12, color: INK },
      xanchor: "left",
      yanchor: "bottom",
      yshift: 10,
    });
    const trace = (tier, name, values, color, textColor) => ({
      type: "bar",
      name,
      x: steps,
      y: values,
      marker: { color, line: { color: INK, width: 1 } },
      text: values.map((v) => (v >= TURN_LABEL_MIN ? `${Math.round(v)}%` : "")),
      textposition: "inside",
      textfont: { color: textColor, size: 10 },
      xaxis: tier === "High-resource" ? "x" : "x2",
      yaxis: tier === "High-resource" ? "y" : "y2",
      showlegend: tier === "High-resource",
      hovertemplate: `${tier}<br>%{x}<br>${name}: %{y:.0f}%<extra></extra>`,
    });

    const traces = [];
    d.tiers.forEach((tier) => {
      traces.push(trace(tier.name, "Web", tier.web, BLUE, "#ffffff"));
      traces.push(trace(tier.name, "Linguistic", tier.linguistic, CREAM, INK));
      traces.push(trace(tier.name, "Expert", tier.expert, GRAY, "#ffffff"));
      traces.push(trace(tier.name, "<|end_research|>", tier.end_research, "#d7d2ca", INK));
    });

    const lay = {
      margin: { l: 52, r: 20, t: 24, b: 44 },
      font: FONT,
      paper_bgcolor: "#fff",
      plot_bgcolor: "#fff",
      barmode: "stack",
      bargap: 0.2,
      legend: { orientation: "h", y: 1.18, x: 0 },
      xaxis: { domain: [0, 0.48], tickfont: { size: 11 } },
      yaxis: { domain: [0, 1], range: [0, 100], ticksuffix: "%", title: "Share of dialogues", gridcolor: "#eee" },
      xaxis2: { domain: [0.52, 1], tickfont: { size: 11 } },
      yaxis2: { domain: [0, 1], range: [0, 100], ticksuffix: "%", showticklabels: false, gridcolor: "#eee" },
      annotations: [tierPanel("High-resource", 0.0), tierPanel("Low- to mid-resource", 0.52)],
    };

    Plotly.newPlot("chart-tooluse-turns", traces, lay, CONFIG);
  }

  function trajQuality(d) {
    const z = d.criteria.map((c) => d[c]);
    const text = z.map((row) => row.map((v) => v.toFixed(2)));
    const heatmap = {
      type: "heatmap",
      x: d.languages,
      y: d.criteria.map(label),
      z,
      text,
      texttemplate: "%{text}",
      textfont: { color: INK, size: 11 },
      zmin: 1,
      zmax: 5,
      colorscale: [
        [0.0, "#f2eee8"],
        [0.35, "#d8dffb"],
        [0.7, "#9fb1ff"],
        [1.0, BLUE],
      ],
      xgap: 1,
      ygap: 1,
      hovertemplate: "%{y}<br>%{x}: %{z:.2f}<extra></extra>",
      colorbar: {
        title: "Score",
        tickvals: [1, 2, 3, 4, 5],
        thickness: 10,
        len: 0.75,
      },
    };

    const lay = {
      margin: { l: 118, r: 30, t: 10, b: 50 },
      font: FONT,
      paper_bgcolor: "#fff",
      plot_bgcolor: "#000",
      xaxis: { tickfont: { size: 12 } },
      yaxis: { tickfont: { size: 12 }, autorange: "reversed" },
    };
    Plotly.newPlot("chart-traj", [heatmap], lay, CONFIG);
  }

  fetch("assets/data/charts.json").then((r) => r.json()).then((d) => {
    toolUse(d.tool_use);
    toolUseTurns(d.tool_use_turns);
    trajQuality(d.traj_quality);
  });
})();
