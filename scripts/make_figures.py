"""Pipeline diagram and results tables as PNG images (for Medium, which has no tables).

  python scripts/make_figures.py      # needs google-chrome and Pillow (system python is fine)

Writes docs/figures/{pipeline,table_whisper,table_parakeet}.png (+ .html sources).
"""
import pathlib
import subprocess

from PIL import Image, ImageChops

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
FONT = '"DejaVu Sans", "Noto Sans", sans-serif'


def render(name: str, body: str, width: int, height: int) -> pathlib.Path:
    html = OUT / f"{name}.html"
    html.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
                    f'html,body{{margin:0;background:#fff;font-family:{FONT};color:#191919}}'
                    f'</style></head><body>{body}</body></html>', encoding="utf-8")
    png = OUT / f"{name}.png"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2", f"--window-size={width},{height}",
                    f"--screenshot={png}", html.as_uri()], check=True, capture_output=True)
    img = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    pad = 40
    img.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0),
              min(bbox[2] + pad, img.width), min(bbox[3] + pad, img.height))).save(png)
    return png


# ---------------------------------------------------------------- pipeline diagram
def pipeline() -> pathlib.Path:
    W, H = 1400, 660

    def box(x, y, w, h, title, content, accent=None, tag=""):
        top = (f'<div style="background:{accent};color:#fff;font-weight:700;font-size:17px;'
               f'padding:9px 16px;border-radius:12px 12px 0 0">{tag}{title}</div>' if accent else
               f'<div style="font-weight:700;font-size:17px;padding:12px 16px 2px">{title}</div>')
        border = accent or "#c9d1d9"
        return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                f'box-sizing:border-box;border:2px solid {border};border-radius:14px;background:#fff">'
                f'{top}<div style="padding:10px 16px;font-size:15px;line-height:1.45;color:#333">'
                f'{content}</div></div>')

    def chip(t, strong=True):
        c = "#191919" if strong else "#777"
        bg = "#e8f1fc" if strong else "#f3f3f3"
        return (f'<span style="display:inline-block;margin:3px 4px 3px 0;padding:3px 10px;'
                f'border-radius:999px;background:{bg};color:{c};font-size:14px">{t}</span>')

    wave = "".join(
        f'<rect x="{6 + i * 9}" y="{30 - a}" width="5" height="{2 * a}" rx="2.5" fill="#8a96a3"/>'
        for i, a in enumerate([4, 9, 15, 7, 21, 26, 12, 18, 25, 10, 5, 14, 22, 27, 16, 8, 19, 24,
                               11, 6, 13, 20, 9, 4, 7, 12, 5]))
    boxes = [
        box(40, 60, 310, 200, "Word list (any size)",
            chip("Kowloon") + chip("Brahman") + chip("Fauchelevent") + chip("Picard") +
            chip("Jaffa") + chip("…", False) +
            '<div style="margin-top:8px;color:#666;font-size:14px">e.g. 1,000 names per clip; '
            'most of them are <b>never spoken</b></div>'),
        box(40, 360, 310, 200, "Audio clip",
            f'<svg width="270" height="60">{wave}</svg>'
            '<div style="margin-top:8px;color:#666;font-size:14px">16 kHz speech, up to 30 s</div>'),
        box(455, 60, 460, 200, "Acoustic verifier",
            '<b>Parakeet-CTC 0.6B</b> listens to the clip once.<br>'
            'Every list entry is scored by how well its spelling fits <i>anywhere</i> '
            'in the audio (CTC keyword spotting).'
            '<div style="margin-top:12px;font-size:14px;color:#444">'
            'e.g. &nbsp;<b>Kowloon</b> <span style="color:#1a7f37">high ✓ keep</span> '
            '&nbsp;·&nbsp; <b>Jaffa</b> <span style="color:#b42318">low ✗ drop</span></div>',
            BLUE, "A · "),
        box(455, 360, 460, 200, "Whisper beam search + trie bonus",
            '<b>Whisper large-v3-turbo</b> decodes as usual, but tokens that continue '
            'a shortlist spelling get <b>+2.0</b>.<br>'
            '<span style="color:#555">Bonus taken back on half-finished names · '
            '<span style="white-space:nowrap">word-boundary check</span> · '
            'each name rewarded at most twice</span>', ORANGE, "B · "),
        box(1020, 60, 340, 200, "Top-10 shortlist",
            chip("Kowloon") + chip("Brahman") + chip("Picard") + chip("… 7 more", False) +
            '<div style="margin-top:8px;color:#666;font-size:14px">only names the audio '
            'supports; stored as a token trie</div>'),
        box(1020, 360, 340, 200, "Transcript",
            '<div style="font-family:Georgia,serif;font-size:17px;line-height:1.5;color:#191919">'
            '“… the ferry crossed to <span style="background:#fde3d6;padding:0 4px;'
            'border-radius:4px;font-weight:700">Kowloon</span> before dawn …”</div>'
            '<div style="margin-top:8px;color:#666;font-size:14px">names spelled as listed; '
            'other words unchanged</div>'),
    ]

    def arrow(d, color="#5a6570", dash=""):
        return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" '
                f'stroke-linejoin="round" {dash} marker-end="url(#ah{color[1:]})"/>')

    def label(x, y, t, anchor="middle"):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="14" fill="#444" '
                f'font-family={FONT!r}>{t}</text>')

    markers = "".join(
        f'<marker id="ah{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/>'
        f'</marker>' for c in ("#5a6570", BLUE, ORANGE))
    svg = (f'<svg width="{W}" height="{H}" style="position:absolute;left:0;top:0">'
           f'<defs>{markers}</defs>'
           + arrow("M350,160 L447,160")
           + arrow("M350,430 L400,430 Q420,430 420,410 L420,250 Q420,230 440,230 L447,230")
           + arrow("M350,470 L447,470")
           + arrow("M915,160 L1012,160", BLUE)
           + arrow("M1190,260 L1190,295 Q1190,310 1175,310 L700,310 Q685,310 685,325 L685,352",
                   BLUE)
           + arrow("M915,460 L1012,460", ORANGE)
           + label(1000, 300, "shortlist spellings → trie", "middle")
           + "</svg>")
    title = ('<div style="position:absolute;left:40px;top:6px;font-size:22px;font-weight:700">'
             'Training-free name biasing for Whisper: listen first, then bias the spelling</div>')
    foot = ('<div style="position:absolute;left:40px;top:590px;font-size:14px;color:#666">'
            'No model weights change. Step A narrows any list to the few names the audio supports; '
            'step B nudges Whisper towards those exact spellings.</div>')
    body = (f'<div style="position:relative;width:{W}px;height:{H}px">{title}{svg}'
            + "".join(boxes) + foot + "</div>")
    return render("pipeline", body, W, H)


# ---------------------------------------------------------------- results tables
def table(name, title, groups, note):
    """groups: list of (group_label or None, rows); row = (label, 6 numbers, style)."""
    cols = ["WER", "B-WER", "U-WER"]
    th = ('style="padding:9px 14px;border:1px solid #c9d1d9;background:#f3f5f7;'
          'font-weight:700;font-size:15px"')
    head = (f'<tr><th {th} rowspan="2" style="padding:9px 14px;border:1px solid #c9d1d9;'
            f'background:#f3f5f7;text-align:left;font-size:15px">Setup</th>'
            f'<th {th} colspan="3">test-clean</th><th {th} colspan="3">test-other (harder audio)</th>'
            f'</tr><tr>' + "".join(f'<th {th}>{c}</th>' for c in cols * 2) + "</tr>")
    rows = []
    for glabel, grows in groups:
        if glabel:
            rows.append(f'<tr><td colspan="7" style="padding:8px 14px;border:1px solid #c9d1d9;'
                        f'background:#fafbfc;font-weight:700;color:#555;font-size:14px">'
                        f'{glabel}</td></tr>')
        for label, nums, style in grows:
            bg = {"ours": "#e8f1fc", "nemo": "#fdece3", "ref": "#ffffff", "": "#ffffff"}[style]
            fw = "700" if style in ("ours", "nemo") else "400"
            color = "#777" if style == "ref" else "#191919"
            cells = "".join(
                f'<td style="padding:8px 14px;border:1px solid #c9d1d9;text-align:right;'
                f'font-variant-numeric:tabular-nums;font-weight:{"700" if (style in ("ours","nemo") and i % 3 == 1) else fw}">'
                f'{v:.2f}</td>' for i, v in enumerate(nums))
            rows.append(f'<tr style="background:{bg};color:{color}">'
                        f'<td style="padding:8px 14px;border:1px solid #c9d1d9;font-weight:{fw}">'
                        f'{label}</td>{cells}</tr>')
    body = (f'<div style="padding:10px 30px;display:inline-block">'
            f'<div style="font-size:21px;font-weight:700;margin-bottom:10px">{title}</div>'
            f'<table style="border-collapse:collapse;font-size:15.5px">{head}{"".join(rows)}</table>'
            f'<div style="margin-top:10px;font-size:13.5px;color:#666;max-width:900px">{note}</div>'
            f'</div>')
    return render(name, body, 1100, 700)


NOTE = ("WER: overall word error rate (%). <b>B-WER</b>: error on the listed rare words. "
        "<b>U-WER</b>: error on all other words. Lower is better. LibriSpeech rare-word benchmark, "
        "1,000-entry list per clip, 2,611 + 2,932 clips. GPU: Modal A100.")


def tables():
    whisper = [(None, [
        ("Whisper, no biasing", (1.85, 7.88, 1.15, 3.83, 16.47, 2.47), ""),
        ("Whisper, whole list in the prompt", (2.15, 8.82, 1.37, 4.79, 16.57, 3.52), ""),
        ("Whisper, CTC shortlist in the prompt", (2.41, 6.79, 1.90, 4.56, 11.51, 3.81), ""),
        ("Whisper, whole list as trie", (1.34, 3.18, 1.12, 2.61, 6.34, 2.21), ""),
        ("Whisper, CTC shortlist as trie (ours)", (1.24, 3.02, 1.03, 2.61, 6.44, 2.20), "ours"),
        ("Whisper, only the true words as trie (upper bound)", (1.25, 2.98, 1.05, 2.53, 6.00, 2.16),
         "ref"),
    ])]
    parakeet = [
        ("Parakeet-TDT 0.6B v2 (beam 8)", [
            ("No boosting", (1.65, 6.86, 1.04, 3.09, 14.62, 1.85), ""),
            ("NeMo boosting, whole list", (1.09, 2.09, 0.97, 2.08, 5.16, 1.75), "nemo"),
            ("NeMo boosting, our CTC shortlist", (1.09, 2.16, 0.97, 2.04, 5.00, 1.72), "ours"),
            ("NeMo boosting, only the true words (upper bound)", (0.97, 1.91, 0.86, 1.89, 4.55, 1.60),
             "ref"),
        ]),
        ("Parakeet-CTC 0.6B (beam 8)", [
            ("No boosting", (1.85, 8.53, 1.07, 3.78, 18.30, 2.21), ""),
            ("NeMo boosting, whole list", (1.11, 2.04, 1.00, 2.49, 6.85, 2.02), "nemo"),
            ("NeMo boosting, our CTC shortlist", (1.14, 2.27, 1.01, 2.48, 6.75, 2.02), "ours"),
        ]),
        ("For reference", [
            ("Whisper + our trie decoder", (1.24, 3.02, 1.03, 2.61, 6.44, 2.20), "ref"),
        ]),
    ]
    return [table("table_whisper", "Whisper large-v3-turbo with a 1,000-entry word list", whisper, NOTE),
            table("table_parakeet", "Parakeet with NVIDIA NeMo phrase boosting (GPU-PB / TurboBias)",
                  parakeet, NOTE + " Boost weight 1.0 (NeMo default).")]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(pipeline())
    for p in tables():
        print(p)
