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
    const totals = d.languages.map((_, i) => d.families.reduce((acc, fam) => acc + d[fam][i], 0));
    traces.push({
      type: "scatter",
      mode: "text",
      x: d.languages,
      y: totals.map((v) => v + 0.08),
      text: totals.map((v) => v.toFixed(1)),
      textposition: "top center",
      textfont: { size: 13, color: INK },
      hoverinfo: "skip",
      showlegend: false,
    });
    Plotly.newPlot("chart-tooluse", traces, layout("Avg tool calls / dialogue", true, d.n_high), CONFIG);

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
      font: { family: FONT.family, size: 13, color: INK },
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
      textfont: { color: textColor, size: 12 },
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
    const x = d.criteria.map((c) => label(c).replace(" ", "<br>"));
    const y = d.languages;
    const z = d.languages.map((_, i) => d.criteria.map((c) => d[c][i]));
    const text = z.map((row) => row.map((v) => v.toFixed(2)));
    const heatmap = {
      type: "heatmap",
      x,
      y,
      z,
      text,
      texttemplate: "%{text}",
      textfont: { color: INK, size: 12 },
      zmin: 2.5,
      zmax: 4.5,
      colorscale: [
        [0.0, "#ffffff"],
        [0.5, "#b8c5ff"],
        [1.0, BLUE],
      ],
      xgap: 1,
      ygap: 1,
      hovertemplate: "%{y}<br>%{x}: %{z:.2f}<extra></extra>",
      showscale: false,
    };

    const nHigh = 6;
    const lay = {
      margin: { l: 52, r: 12, t: 62, b: 18 },
      font: FONT,
      paper_bgcolor: "#fff",
      plot_bgcolor: "#000",
      xaxis: { tickfont: { size: 14 }, side: "top" },
      yaxis: { tickfont: { size: 13 }, autorange: "reversed" },
      shapes: [{
        type: "line",
        xref: "paper",
        yref: "paper",
        x0: 0,
        x1: 1,
        y0: 1 - (nHigh / y.length),
        y1: 1 - (nHigh / y.length),
        line: { color: INK, width: 1 },
      }],
    };
    Plotly.newPlot("chart-traj", [heatmap], lay, CONFIG);
  }

  function humanEval(d) {
    const TIE = "#c4c4c4";
    const LABEL_MIN = 20;
    const row = document.getElementById("humaneval-toggles");

    function draw(view) {
      const tie = view.smith.map((s, i) => 100 - s - view.teacher[i]);
      const side = (name, values, base, color, textColor, sign = 1) => ({
        type: "bar",
        orientation: "h",
        name,
        y: d.languages,
        x: values.map((v) => sign * v),
        base,
        customdata: values,
        marker: { color, line: { color: INK, width: 1 } },
        text: values.map((v) => (name === "Tie" ? "" : `${v}%`)),
        textposition: values.map((v) => (v >= LABEL_MIN ? "inside" : "outside")),
        insidetextanchor: "end",
        textfont: { size: 12 },
        insidetextfont: { color: textColor, size: 12 },
        outsidetextfont: { color: INK, size: 12 },
        cliponaxis: false,
        hovertemplate: `%{y}<br>${name}: %{customdata:.0f}%<extra></extra>`,
      });
      const traces = [
        side("DataSmith", view.smith, tie.map((t) => -t / 2), BLUE, "#ffffff", -1),
        side("Teacher-only", view.teacher, tie.map((t) => t / 2), CREAM, INK),
        side("Tie", tie, tie.map((t) => -t / 2), TIE, INK),
      ];
      const ticks = [-100, -75, -50, -25, 0, 25, 50, 75, 100];
      const lay = {
        margin: { l: 96, r: 16, t: 12, b: 44 },
        font: FONT,
        paper_bgcolor: "#fff",
        plot_bgcolor: "#fff",
        barmode: "overlay",
        bargap: 0.28,
        legend: { orientation: "h", y: 1.1, x: 0, traceorder: "normal" },
        xaxis: { range: [-105, 105], tickvals: ticks, ticktext: ticks.map((t) => String(Math.abs(t))), title: "Win rate (%)", gridcolor: "#eee", zeroline: true, zerolinecolor: INK },
        yaxis: { autorange: "reversed", tickfont: { size: 13 } },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: d.n_high - 0.5, y1: d.n_high - 0.5, line: { color: INK, width: 1, dash: "dot" } }],
      };
      Plotly.react("chart-humaneval", traces, lay, CONFIG);
      row.querySelectorAll(".btn").forEach((b) => b.classList.toggle("is-active", b.dataset.view === view.name));
    }

    d.views.forEach((view) => {
      const btn = document.createElement("button");
      btn.className = "btn";
      btn.textContent = view.name;
      btn.dataset.view = view.name;
      btn.addEventListener("click", () => draw(view));
      row.appendChild(btn);
    });
    draw(d.views[0]);
  }

  fetch("assets/data/charts.json").then((r) => r.json()).then((d) => {
    humanEval(d.humaneval);
    toolUse(d.tool_use);
    toolUseTurns(d.tool_use_turns);
    trajQuality(d.traj_quality);
  });
})();
