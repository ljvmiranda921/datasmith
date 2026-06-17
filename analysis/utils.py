SMALL = 8
MEDIUM = 10
LARGE = 12

BLUE = "#254eff"
OFFWHITE = "#f8ecda"
DARK = "#35302e"


PLOT_CONFIG = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": MEDIUM,
    "axes.titlesize": LARGE,
    "axes.labelsize": MEDIUM,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "legend.fontsize": SMALL,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
}

LOW_MID = ["Yoruba", "Swahili", "Cebuano", "Tagalog", "Indonesian", "Czech"]
HIGH = ["Arabic", "Japanese", "Spanish", "French", "German"]

RESOURCE_CLASS = {
    "Arabic": 5,
    "German": 5,
    "French": 5,
    "Spanish": 5,
    "Japanese": 5,
    "Czech": 4,
    "Indonesian": 3,
    "Tagalog": 3,
    "Cebuano": 3,
    "Swahili": 2,
    "Yoruba": 2,
}

ISO3 = {
    "Arabic": "ara",
    "German": "deu",
    "French": "fra",
    "Spanish": "spa",
    "Japanese": "jpn",
    "Czech": "ces",
    "Indonesian": "ind",
    "Tagalog": "tgl",
    "Cebuano": "ceb",
    "Swahili": "swa",
    "Yoruba": "yor",
}


FAMILIES = ["Web", "Linguistic", "Expert"]
TOOL_FAMILY = {
    "web_search": "Web",
    "web_news_search": "Web",
    "web_read_url": "Web",
    "wikipedia_search": "Web",
    "wikipedia_fetch_page": "Web",
    "linguistic_wiktionary_lookup": "Linguistic",
    "linguistic_translate_word": "Linguistic",
    "linguistic_search_grammar": "Linguistic",
    "linguistic_read_grammar_page": "Linguistic",
    "expert_translate_text": "Expert",
    "expert_consult_multilingual_lm": "Expert",
    "expert_language_id": "Expert",
}
