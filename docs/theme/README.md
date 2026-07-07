# Chia — design system

A small, portable style for static sites. Univers Light body, Tomato Grotesk display,
brand blue, warm neutrals, and hard-offset "retro" shadows on a clean white page.

## Reuse in another project

1. Copy `chia.css` and a `fonts/` folder next to it. Fonts needed:
   `UniversLight/Regular/Bold.ttf` and `TomatoGrotesk-Regular/Medium/SemiBold/Bold.otf`.
2. `<link rel="stylesheet" href="chia.css">` in the page `<head>`.
3. Wrap content in `<main class="chia-page">` (centered column, max-width 880px).
4. Retheme by editing the `:root` tokens only.

## The spec

**Fonts**
- Body: **Univers Light** (`--font-body`, weight 300). Emphasis is medium (500), which maps to
  Univers Regular. Bold (700) exists but is used sparingly.
- Display / headings and the brand name: **Tomato Grotesk**.
- Mono: system mono for code and tool calls.

**Type**
- Base 17px, **line-height 1.3** (130% leading), **letter-spacing 0** (tracking 0).
- Headings use `text-wrap: balance`, paragraphs use `text-wrap: pretty`.
- `h1` 3rem / blue, `h2` 1.65rem / blue, `h3` 1.2rem / ink. Captions 0.9rem / muted / 1.3.

**Palette** (edit in `:root`)
- `--blue #254eff` accent, `--cream #f8ecda` warm accent, `--ink #1a1a1a` text/borders,
  `--white #ffffff` page, `--muted #5a554f` secondary, `--rule #e2ddd4` hairlines,
  `--panel #f4f2ee` soft gray boxes.

**Depth**
- Square corners (no radius), 1.5px `--ink` borders, and hard-offset shadows with **no blur**:
  `--shadow-sm: 3px 3px 0 ink`, `--shadow-md: 5px 5px 0 ink`.
- Interactive elements lift on hover (`translate(-1px,-1px)` + bigger shadow) and press on
  click (`translate(3px,3px)` + no shadow).

**Components** (classes in `chia.css`)
- `.brand` — display-face blue name, e.g. `<span class="brand">DataSmith</span>`.
- `.btn` / `.btn.is-active` — retro buttons and toggles.
- `.panel` / `.panel--small` — soft gray boxes (abstract, code, callouts).
- `table.chia` — minimal booktabs tables (three horizontal ink rules, no verticals,
  tabular-nums, header in body font at weight 500; `tr.is-highlight` for the "ours" row).
- `.msg.user` / `.msg.assistant` — blue and cream chat bubbles.
- `.caption` — figure/table/chart captions.

**Principles**
- Clean white background, generous but tight leading, minimal borders.
- Prefer hard offset shadows over soft blurred ones and over heavy borders.
- Do not use em dashes or semicolons in prose. Left-aligned, never justified.
