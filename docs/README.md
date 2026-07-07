# DataSmith project website

Static single-page site (plain HTML, CSS, JS) served via GitHub Pages at
**https://ljvmiranda921.github.io/datasmith/**. No build step is required to serve it.

## Structure

```
docs/
├── index.html                 # the page (all sections + SEO tags)
├── css/{fonts.css, style.css}  # Tomato Grotesk headings, Arial body, Gradio palette
├── js/
│   ├── trajectory.js           # per-language research/generation viewer
│   ├── charts.js               # Plotly bar charts (per-language, benchmarks, tool use, trajectory quality)
│   └── main.js                 # copy-citation button
├── assets/
│   ├── smith_framework.png, cambridge_logo.png, ltl_logo2.svg
│   ├── fonts/TomatoGrotesk/*.otf
│   └── data/{trajectories.json, charts.json}   # generated, see below
├── DataSmith-TechReport.pdf    # the report, served by Pages
├── build_site_data.py          # regenerates the two JSON files
├── robots.txt, sitemap.xml, .nojekyll
```

## Preview locally

```bash
python -m http.server --directory docs 8000
# open http://localhost:8000/
```

## Regenerate the data (only when results change)

`assets/data/trajectories.json` and `assets/data/charts.json` are prebuilt and committed, so the
site works offline. To rebuild them (pulls the `gsd-smith-{language}` and `gsd-judgelm-traj-{language}`
datasets from the Hub and picks one example trajectory per language):

```bash
PYTHONPATH=. python docs/build_site_data.py
```

The per-language and benchmark numbers are hardcoded in `build_site_data.py` from the tech-report
tables. Update them there if the results change. Tool-use and trajectory-quality numbers are
computed from the datasets.

## Deploy (GitHub Pages)

1. Push `docs/` to the `main` branch of `github.com/ljvmiranda921/datasmith`.
2. Repo **Settings -> Pages -> Build and deployment**: Source = `Deploy from a branch`,
   Branch = `main`, Folder = `/docs`. Save.
3. The site publishes at `https://ljvmiranda921.github.io/datasmith/` within a minute.

`.nojekyll` disables Jekyll so the plain files are served as-is. All asset paths are relative, so
the site works under the `/datasmith/` subpath. If you move to a custom domain, add a `CNAME` file
in `docs/` and update the absolute URLs in `index.html`, `robots.txt`, and `sitemap.xml`.
