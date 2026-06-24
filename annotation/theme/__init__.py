from __future__ import annotations

import gradio as gr
from gradio.themes.utils import colors, fonts, sizes

CHIABLUE = "#254eff"
CHIACREAM = "#f8ecda"
INK = "#1a1a1a"
PAPER = "#fffdf7"


class ChiaTheme(gr.themes.Base):
    def __init__(self):
        super().__init__(
            primary_hue=colors.blue,
            secondary_hue=colors.blue,
            neutral_hue=colors.stone,
            font=[fonts.LocalFont("Arial"), "sans-serif"],
            radius_size=sizes.radius_none,
            text_size=sizes.text_md,
        )
        super().set(
            body_background_fill=CHIACREAM,
            body_text_color=INK,
            background_fill_primary=PAPER,
            background_fill_secondary=CHIACREAM,
            block_background_fill=PAPER,
            block_border_width="1px",
            block_border_color=INK,
            block_shadow="none",
            block_title_text_color=INK,
            block_label_text_color=INK,
            border_color_primary=INK,
            input_background_fill=PAPER,
            input_background_fill_focus=PAPER,
            input_border_width="1px",
            input_border_color=INK,
            input_border_color_focus=CHIABLUE,
            input_shadow="none",
            input_shadow_focus="none",
            button_primary_background_fill=CHIABLUE,
            button_primary_background_fill_hover=CHIABLUE,
            button_primary_text_color="#ffffff",
            button_primary_border_color=INK,
            button_secondary_background_fill=PAPER,
            button_secondary_text_color=INK,
            button_secondary_border_color=INK,
            link_text_color=CHIABLUE,
            color_accent=CHIABLUE,
            color_accent_soft=CHIACREAM,
        )


chia = ChiaTheme()
