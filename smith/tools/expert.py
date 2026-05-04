from __future__ import annotations

import os

import litellm

from smith.tools import register

litellm.suppress_debug_info = True

_glotlid_model = None


def translate_text(text: str, source_lang: str = "en", target_lang: str = "tl") -> str:
    """Translate text using a dedicated translation model"""
    model = os.environ.get("SMITH_TRANSLATION_MODEL")
    api_base = os.environ.get("SMITH_TRANSLATION_API_BASE")

    if not model:
        return (
            "Error: expert_translate_text is not configured. "
            "Set SMITH_TRANSLATION_MODEL and SMITH_TRANSLATION_API_BASE."
        )

    if not text.strip():
        return ""

    try:
        kwargs = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"<<<source>>>{source_lang}"
                        f"<<<target>>>{target_lang}"
                        f"<<<text>>>{text}"
                    ),
                },
            ],
            "temperature": 0,
        }
        if api_base:
            kwargs["api_base"] = api_base
        response = litellm.completion(**kwargs)
        translated = response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: expert_translate_text failed: {e}"

    return f"Translation ({source_lang} to {target_lang}):\n\n{translated}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "expert_translate_text",
            "description": (
                "Translate a passage of text from one language to another "
                "using a dedicated translation model. Use this for "
                "sentence or paragraph-level translation — for single "
                "word lookups, use linguistic_translate_word instead. "
                "Also useful for back-translation to verify meaning. "
                "IMPORTANT: source_lang and target_lang must be ISO "
                "639-1 Alpha-2 codes (e.g., 'en', 'tl', 'sw'), not "
                "full language names."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to translate.",
                    },
                    "source_lang": {
                        "type": "string",
                        "description": (
                            "Source language as an ISO 639-1 Alpha-2 code (e.g., 'en', 'tl', 'sw', 'de'). "
                            "Default: 'en'."
                        ),
                        "default": "en",
                    },
                    "target_lang": {
                        "type": "string",
                        "description": (
                            "Target language as an ISO 639-1 Alpha-2 code (e.g., 'tl', 'sw', 'de', 'zh', 'id')."
                        ),
                    },
                },
                "required": ["text", "target_lang"],
            },
        },
    },
    func=translate_text,
)


def consult_multilingual_lm(query: str, lang: str = "English") -> str:
    """Ask a strong expert multilingual LM for help with the target language"""
    model = os.environ.get("SMITH_MULTILINGUAL_MODEL")
    api_base = os.environ.get("SMITH_MULTILINGUAL_API_BASE")
    if not model:
        return (
            "Error: expert_consult_multilingual_lm is not configured. "
            "Set SMITH_MULTILINGUAL_MODEL and SMITH_MULTILINGUAL_API_BASE."
        )

    if not query.strip():
        return ""

    try:
        kwargs = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are a language expert fluent in {lang}. "
                        f"Respond in {lang} unless asked otherwise. "
                        f"Be concise and direct."
                    ),
                },
                {"role": "user", "content": query},
            ],
            "temperature": 0.3,
        }
        if api_base:
            kwargs["api_base"] = api_base
        response = litellm.completion(**kwargs)
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: expert_consult_multilingual_lm failed: {e}"

    return f"Expert response ({lang}):\n\n{answer}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "expert_consult_multilingual_lm",
            "description": (
                "Ask a strong multilingual language model for help. Use "
                "this to verify phrasing, check grammar, suggest idioms, "
                "or get a second opinion on generated text in the target "
                "language. The model responds in the specified language."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Your question or instruction (can be in English or the target language).",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Target language for the response (e.g., 'Tagalog', 'Swahili', 'German') Default: 'English'.",
                        "default": "English",
                    },
                },
                "required": ["query"],
            },
        },
    },
    func=consult_multilingual_lm,
)


def identify_language(text: str, top_k: int = 1) -> str:
    """Identify the language of a text passage using GlotLID."""
    if not text.strip():
        return ""

    text_clean = text.replace("\n", " ").strip()

    if len(text_clean) < 5:
        return "Warning: text is very short. Language ID may be unreliable."

    try:
        model = _load_glotlid()
    except Exception as e:
        return f"Error: could not load GlotLID model: {e}"

    top_k = max(1, min(top_k, 5))
    labels, scores = model.predict(text_clean, k=top_k)

    if top_k == 1:
        code = labels[0].replace("__label__", "")
        return f"Detected language: {code} (confidence: {scores[0]:.2f})"

    lines = []
    for label, score in zip(labels, scores):
        code = label.replace("__label__", "")
        lines.append(f"- {code} (confidence: {score:.2f})")
    return "Language identification results:\n" + "\n".join(lines)


def _load_glotlid():
    global _glotlid_model
    if _glotlid_model is None:
        import fasttext
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin")
        _glotlid_model = fasttext.load_model(path)
    return _glotlid_model


register(
    schema={
        "type": "function",
        "function": {
            "name": "expert_language_id",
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
