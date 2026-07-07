(function () {
  const btn = document.querySelector(".copy-btn");
  if (btn) {
    btn.addEventListener("click", () => {
      const text = document.getElementById("bibtex").textContent;
      navigator.clipboard.writeText(text).then(() => {
        const original = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = original; }, 1500);
      });
    });
  }

  const TOOLS = {
    web: {
      title: "Web",
      grounds: "General knowledge and factual grounding, the sources most multilingual datasets are built from (search, Wikipedia, news).",
      api: "web_search, web_news_search, web_read_url, wikipedia_search, wikipedia_fetch_page",
    },
    linguistic: {
      title: "Linguistic resources",
      grounds: "The language itself, its vocabulary, morphology, and usage, drawn from dictionaries, bilingual lexicons, and grammar books.",
      api: "linguistic_wiktionary_lookup, linguistic_translate_word (PanLex), linguistic_search_grammar, linguistic_read_grammar_page",
    },
    expert: {
      title: "Expert systems",
      grounds: "Specialised models that verify and refine the output, such as translators, language identification, and strong multilingual LMs.",
      api: "expert_translate_text (TranslateGemma), expert_language_id (GlotLID), expert_consult_multilingual_lm",
    },
  };

  const note = document.getElementById("tool-note");
  const hots = document.querySelectorAll(".fig-hover-wrap .hot");
  if (note && hots.length) {
    const hint = note.innerHTML;
    hots.forEach((hot) => {
      hot.addEventListener("mouseenter", () => {
        const t = TOOLS[hot.dataset.tool];
        hots.forEach((h) => h.classList.toggle("is-active", h === hot));
        note.innerHTML = `<h4>${t.title}</h4><p><span class="tn-label">Grounds:</span> ${t.grounds}</p><p><span class="tn-label">Tools we built:</span> <code>${t.api}</code></p>`;
      });
    });
    const wrap = document.querySelector(".fig-hover-wrap");
    wrap.addEventListener("mouseleave", () => {
      hots.forEach((h) => h.classList.remove("is-active"));
      note.innerHTML = hint;
    });
  }
})();
