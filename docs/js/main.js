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
})();
