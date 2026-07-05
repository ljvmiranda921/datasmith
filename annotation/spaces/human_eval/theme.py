from __future__ import annotations

import gradio as gr
from gradio.themes.utils import colors, fonts, sizes

CHIABLUE = "#254eff"
CHIACREAM = "#f8ecda"
INK = "#1a1a1a"
WHITE = "#ffffff"

CHIA_TEXT = sizes.Size(name="chia_text", xxs="8px", xs="10px", sm="12px", md="14px", lg="17px", xl="20px", xxl="24px")  # fmt: skip


class ChiaTheme(gr.themes.Base):
    def __init__(self):
        super().__init__(
            primary_hue=colors.blue,
            secondary_hue=colors.blue,
            neutral_hue=colors.stone,
            font=[fonts.LocalFont("Arial"), "sans-serif"],
            radius_size=sizes.radius_none,
            text_size=CHIA_TEXT,
        )
        super().set(
            body_background_fill=WHITE,
            body_text_color=INK,
            body_text_size="*text_md",
            body_text_weight="600",
            background_fill_primary=WHITE,
            background_fill_secondary=WHITE,
            block_background_fill=WHITE,
            block_border_width="1px",
            block_border_color=INK,
            block_shadow="none",
            block_title_text_color=INK,
            block_title_text_weight="800",
            block_label_text_color=INK,
            border_color_primary=INK,
            input_background_fill=WHITE,
            input_background_fill_focus=WHITE,
            input_border_width="1px",
            input_border_color=INK,
            input_border_color_focus=CHIABLUE,
            input_text_weight="300",
            input_shadow="none",
            input_shadow_focus="none",
            button_primary_background_fill=CHIABLUE,
            button_primary_background_fill_hover=CHIABLUE,
            button_primary_text_color=WHITE,
            button_primary_border_color=INK,
            button_secondary_background_fill=WHITE,
            button_secondary_text_color=INK,
            button_secondary_border_color=INK,
            link_text_color=CHIABLUE,
            color_accent=CHIABLUE,
            color_accent_soft=CHIACREAM,
        )


chia = ChiaTheme()

CHIA_CSS = f"""
.gradio-container {{ max-width: 1100px !important; margin: 0 auto !important; }}
.score-radio .wrap {{ flex-wrap: nowrap !important; }}
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4 {{ color: {CHIABLUE} !important; }}
.user-row .message {{ background: {CHIABLUE} !important; color: {WHITE} !important; border-radius: 16px !important; }}
.bot-row .message {{ background: {CHIACREAM} !important; color: {CHIABLUE} !important; border-radius: 16px !important; }}
.user-row .message *, .bot-row .message * {{ background: transparent !important; color: inherit !important; }}
.gradio-container button {{ box-shadow: 3px 3px 0 {INK} !important; transition: transform 0.06s ease, box-shadow 0.06s ease !important; }}
.gradio-container button:hover {{ transform: translate(-1px, -1px) !important; box-shadow: 5px 5px 0 {INK} !important; }}
.gradio-container button:active {{ transform: translate(3px, 3px) !important; box-shadow: 0 0 0 {INK} !important; }}
"""
