from __future__ import annotations

from smith.tools import register

_model = None


def identify_language(text: str, top_k: int = 1) -> str:
    """Identify the language of a text passage using GlotLID."""
    if not text.strip():
        return ""

    text_clean = text.replace("\n", " ").strip()

    if len(text_clean) < 5:
        return "Warning: text is very short. Language ID may be unreliable."

    try:
        model = _load_model()
    except Exception as e:
        return f"Error: could not load GlotLID model: {e}"

    top_k = max(1, min(top_k, 5))
    labels, scores = model.predict(text_clean, k=top_k)

    if top_k == 1:
        code = labels[0].replace("__label__", "")
        return f"Detected language: {code} " f"(confidence: {scores[0]:.2f})"

    lines = []
    for label, score in zip(labels, scores):
        code = label.replace("__label__", "")
        lines.append(f"- {code} (confidence: {score:.2f})")
    return "Language identification results:\n" + "\n".join(lines)


def _load_model():
    global _model
    if _model is None:
        import fasttext
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")
        _model = fasttext.load_model(path)
    return _model


register(
    schema={
        "type": "function",
        "function": {
            "name": "language_id.identify",
            "description": (
                "Identify the language of a text passage. "
                "Returns an ISO 639-3 code with script "
                "(e.g., tgl_Latn, ceb_Latn, eng_Latn) "
                "and a confidence score. Use to verify "
                "generated text is in the target language."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to identify.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top predictions (1-5, default 1).",
                        "default": 1,
                    },
                },
                "required": ["text"],
            },
        },
    },
    func=identify_language,
)
