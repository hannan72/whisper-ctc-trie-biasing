"""Render docs/solution_<lang>.md (whichever exist) to HTML and PDF (Chrome headless).

  python scripts/render_docs.py
"""
import pathlib
import re
import subprocess

import markdown

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: %(font)s; font-size: 10.5pt; line-height: 1.6; color: #1a1a1a; }
h1 { font-size: 19pt; line-height: 1.3; margin: 0 0 4pt; }
h1 + p { color: #444; margin-top: 2pt; }
h2 { font-size: 13.5pt; margin: 18pt 0 6pt; border-bottom: 1px solid #ccc; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
table { border-collapse: collapse; width: 100%%; margin: 6pt 0 10pt; font-size: 9.3pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #c8c8c8; padding: 3pt 5pt; }
th { background: #f0f0f0; }
td:not(:first-child), th:not(:first-child) { text-align: center; }
tr:has(strong) td { background: #eef5ff; }
pre { background: #f6f6f6; border: 1px solid #ddd; padding: 7pt; font-size: 8.4pt;
      line-height: 1.35; overflow: hidden; white-space: pre-wrap; page-break-inside: avoid;
      direction: ltr; text-align: left; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.88em;
       direction: ltr; unicode-bidi: isolate; }
pre code { font-size: 1em; }
li { margin: 2pt 0; }
bdi { white-space: nowrap; }
"""


def isolate_latin(html: str) -> str:
    """In RTL text, wrap hyphenated Latin terms (B-WER, test-clean) in <bdi> so they keep
    their order and do not break at the hyphen. Code and existing <bdi> are left alone."""
    out, skip = [], 0
    for part in re.split(r"(<[^>]+>)", html):
        if part.startswith("<"):
            tag = re.match(r"</?(\w+)", part)
            if tag and tag.group(1) in ("code", "pre", "bdi"):
                skip += -1 if part.startswith("</") else 1
            out.append(part)
        elif skip:
            out.append(part)
        else:
            out.append(re.sub(r"\b[A-Za-z0-9.]+(?:-[A-Za-z0-9.]+)+\b", r"<bdi>\g<0></bdi>", part))
    return "".join(out)

FONTS = {
    "en": '"DejaVu Sans", "Noto Sans", sans-serif',
    "fa": '"Vazirmatn", "Noto Sans Arabic", "Noto Naskh Arabic", "DejaVu Sans", sans-serif',
}


def render(lang: str) -> pathlib.Path:
    src = DOCS / f"solution_{lang}.md"
    body = markdown.markdown(src.read_text(encoding="utf-8"),
                             extensions=["tables", "fenced_code"])
    direction = "rtl" if lang == "fa" else "ltr"
    if lang == "fa":
        body = isolate_latin(body)
    html = (f'<!DOCTYPE html><html lang="{lang}" dir="{direction}"><head><meta charset="utf-8">'
            f"<style>{CSS % {'font': FONTS[lang]}}</style></head><body>{body}</body></html>")
    out_html = DOCS / f"solution_{lang}.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = DOCS / f"solution_{lang}.pdf"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()],
                   check=True, capture_output=True)
    return out_pdf


if __name__ == "__main__":
    for lang in ("en", "fa"):
        if (DOCS / f"solution_{lang}.md").exists():
            print(render(lang))
