import json
import re
import subprocess
import sys
from pathlib import Path

import httpx

from smith.tools import register

_TIMEOUT = 10
_USER_AGENT = "smith-grounding/0.1 (https://github.com/ljvmiranda921; research)"
_WIKTIONARY_API = "https://en.wiktionary.org/w/api.php"


def wiktionary_lookup(word: str, lang: str = "English") -> str:
    """Look up a word on Wiktionary for a specific language."""
    try:
        text = _find_lang_section(word, lang)
    except Exception as e:
        return f"Error: dictionary_lookup failed: {e}"

    if text is None:
        return (
            f"No {lang} entry found for '{word}' on Wiktionary. "
            f"The word may not have a {lang} section, or it may be "
            f"spelled differently."
        )

    source = f"https://en.wiktionary.org/wiki/{word.replace(' ', '_')}"
    return f"Word: {word}\nLanguage: {lang}\nSource: {source}\n\n{text}"


def _find_lang_section(word: str, lang: str) -> str | None:
    """Fetch just the target-language section of a Wiktionary page.

    Returns the section HTML as plain text, or None if not found.
    """
    resp = httpx.get(
        _WIKTIONARY_API,
        params={
            "action": "parse",
            "page": word,
            "prop": "sections",
            "format": "json",
        },
        headers={"User-Agent": _USER_AGENT},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()

    if "error" in data:
        return None

    sections = data.get("parse", {}).get("sections", [])

    section_idx = None
    for s in sections:
        if s.get("level") == "2" and s.get("line", "").strip() == lang:
            section_idx = s["index"]
            break

    if section_idx is None:
        return None

    resp = httpx.get(
        _WIKTIONARY_API,
        params={
            "action": "parse",
            "page": word,
            "section": section_idx,
            "prop": "text",
            "format": "json",
        },
        headers={"User-Agent": _USER_AGENT},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    html = resp.json().get("parse", {}).get("text", {}).get("*", "")

    text = _strip_html(html)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


register(
    schema={
        "type": "function",
        "function": {
            "name": "linguistic.wiktionary_lookup",
            "description": (
                "Look up a word on Wiktionary to get its definition, part "
                "of speech, example sentences, and morphology in a specific "
                "language. Use this to verify vocabulary, check word usage, "
                "or find example sentences in the target language. Searches "
                "English Wiktionary, which has entries for all languages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "The word to look up (in the target language's script).",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Language name as it appears on Wiktionary (e.g., 'Tagalog', 'Swahili', 'German', 'English'). Default: 'English'.",
                        "default": "English",
                    },
                },
                "required": ["word"],
            },
        },
    },
    func=wiktionary_lookup,
)

_DICTS: dict[tuple[str, str], dict[str, list[str]]] = {}
_DICT_DIR = Path("data/dicts")


def translate_word_panlex(
    word: str, source_lang: str = "eng", target_lang: str = "tgl"
) -> str:
    """Translate a word using a pre-built PanLex bilingual dictionary."""
    path = _DICT_DIR / f"{source_lang}-{target_lang}.json"
    lock = path.with_suffix(".building")

    if path.exists():
        d = _load_dict(source_lang, target_lang)
        hits = d.get(word.lower(), [])
        if not hits:
            return f"No translation found for '{word}' ({source_lang} to {target_lang})."  # fmt: skip
        lines = "\n".join(f"- {t}" for t in hits)
        return f"Translations of '{word}' ({source_lang} to {target_lang}):\n{lines}"

    elif lock.exists():
        return (
            f"Dictionary for {source_lang} to {target_lang} is still "
            f"being built. Use linguistic.wiktionary_lookup or web.search instead."
        )

    else:
        # If first call, let's build in the background
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.touch()
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "smith.utils.build_panlex_dict",
                "--source",
                source_lang,
                "--target",
                target_lang,
            ]
        )
        return (
            f"Building {source_lang} to {target_lang} dictionary (first use). "
            f"This runs in the background. Use linguistic.wiktionary_lookup or web.search"
            f"for now."
        )


def _load_dict(source_lang: str, target_lang: str) -> dict[str, list[str]]:
    """Load cached bilingual dictionary"""
    key = (source_lang, target_lang)
    if key not in _DICTS:
        path = _DICT_DIR / f"{source_lang}-{target_lang}.json"
        if not path.exists():
            return {}
        with path.open() as f:
            _DICTS[key] = json.load(f)
    return _DICTS[key]


register(
    schema={
        "type": "function",
        "function": {
            "name": "linguistic.translate_word",
            "description": (
                "Translate a word from one language to another using a "
                "bilingual dictionary. Uses ISO 639-3 language codes "
                "(e.g., 'eng' for English, 'tgl' for Tagalog, 'swh' for "
                "Swahili). If the dictionary for a language pair hasn't "
                "been built yet, it will be built automatically in the "
                "background — use linguistic.wiktionary_lookup or web.search in the "
                "meantime."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "The word to translate.",
                    },
                    "source_lang": {
                        "type": "string",
                        "description": "Source language ISO 639-3 code (default 'eng').",
                        "default": "eng",
                    },
                    "target_lang": {
                        "type": "string",
                        "description": (
                            "Target language ISO 639-3 code (e.g., 'tgl', 'swh', 'ceb', 'deu').",
                        ),
                    },
                },
                "required": ["word", "target_lang"],
            },
        },
    },
    func=translate_word_panlex,
)
