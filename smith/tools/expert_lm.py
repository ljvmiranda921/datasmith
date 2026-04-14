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
