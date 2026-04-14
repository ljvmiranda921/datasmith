import os

import litellm

from smith.tools import register

litellm.suppress_debug_info = True


def translate_text(text: str, source_lang: str = "en", target_lang: str = "tl") -> str:
    """Translate text using a dedicated translation model"""
    model = os.environ.get("SMITH_TRANSLATION_MODEL")
    api_base = os.environ.get("SMITH_TRANSLATION_API_BASE")

    if not model:
        return (
            "Error: expert_lm.translate_text is not configured. "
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
        return f"Error: expert_lm.translate_text failed: {e}"

    return f"Translation ({source_lang} to {target_lang}):\n\n{translated}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "expert_lm.translate_text",
            "description": (
                "Translate a passage of text from one language to another "
                "using a dedicated translation model. Use this for "
                "sentence or paragraph-level translation — for single "
                "word lookups, use linguistic.translate_word instead. "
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
            "Error: expert_lm.consult_multilingual_lm is not configured. "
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
        return f"Error: expert_lm.consult_multilingual_lm failed: {e}"

    return f"Expert response ({lang}):\n\n{answer}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "expert_lm.consult_multilingual_lm",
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
