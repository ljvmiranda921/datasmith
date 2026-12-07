(function () {
  const HIGH = ["Arabic", "Czech", "German", "French", "Japanese", "Spanish"];
  const LOW = ["Cebuano", "Indonesian", "Swahili", "Tagalog", "Yoruba"];
  let data = null;

  function esc(value) {
    const div = document.createElement("div");
    div.textContent = value == null ? "" : String(value);
    return div.innerHTML;
  }

  function fmtArgs(args) {
    if (!args) return "";
    return Object.entries(args)
      .filter(([, v]) => v !== null && v !== undefined)
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
  }

  function stepCard(cls, title, body) {
    return `<div class="step ${cls}"><div class="step-title">${title}</div><div class="step-body">${body}</div></div>`;
  }

  function renderResearch(trace) {
    return (trace || []).map((step) => {
      const kind = step.type || "";
      const name = esc(step.name || "");
      if (kind === "tool_call") {
        return stepCard("tool-call", `\u{1F527} tool_call · ${name}`, `${name}(${esc(fmtArgs(step.arguments))})`);
      }
      if (kind === "tool_result") {
        return stepCard("tool-result", `\u{1F4C4} tool_result · ${name}`, esc(step.content || ""));
      }
      if (kind === "thinking") {
        return stepCard("thinking", "\u{1F9E0} thinking", esc(step.content || ""));
      }
      return "";
    }).join("");
  }

  function renderGeneration(messages) {
    return (messages || []).map((m) => {
      const role = m.role === "assistant" ? "assistant" : "user";
      return `<div class="msg ${role}">${esc(m.content || "")}</div>`;
    }).join("");
  }

  function show(lang) {
    const traj = data[lang];
    if (!traj) return;
    document.querySelectorAll("#examples .toggle-row .btn").forEach((b) => b.classList.toggle("is-active", b.dataset.lang === lang));
    document.getElementById("traj-seed-text").textContent = traj.seed_prompt;
    const src = document.getElementById("traj-seed-source");
    if (src) src.textContent = traj.source ? `from ${traj.source}` : "";
    const research = document.getElementById("traj-research");
    const generation = document.getElementById("traj-generation");
    research.innerHTML = renderResearch(traj.agent_trace);
    generation.innerHTML = renderGeneration(traj.messages);
    research.scrollTop = 0;
    generation.scrollTop = 0;
  }

  function addButtons(containerId, langs) {
    const row = document.getElementById(containerId);
    langs.forEach((lang) => {
      const btn = document.createElement("button");
      btn.className = "btn";
      btn.textContent = lang;
      btn.dataset.lang = lang;
      btn.addEventListener("click", () => show(lang));
      row.appendChild(btn);
    });
  }

  fetch("assets/data/trajectories.json").then((r) => r.json()).then((d) => {
    data = d;
    addButtons("traj-toggles-high", HIGH);
    addButtons("traj-toggles-low", LOW);
    show("Yoruba");
  });
})();
