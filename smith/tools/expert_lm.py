import os

import litellm

from smith.tools import register

litellm.suppress_debug_info = True


def translate_text(
    text: str, source_lang: str = "English", target_lang: str = "Tagalog"
) -> str:
    """Translate text using a dedicated translation model"""
    model = os.environ.get("SMITH_TRANSLATION_MODEL")
    api_base = os.environ.get("SMITH_TRANSLATION_API_BASE")

    if not model:
        return (
            "Error: expert_lm.translate_text is not configured. "
            "Set SMITH_TRANSLATION_MODEL and SMITH_TRANSLATION_API_BASE."
        )
