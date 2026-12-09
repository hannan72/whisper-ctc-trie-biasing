"""Headline chart for the article: B-WER (error on listed rare words) by setup.
Renders docs/figures/bwer_chart.{html,png} with Chrome headless (no matplotlib needed)."""
import pathlib
import subprocess

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "figures"
ROWS = [  # label, test-clean B-WER, test-other B-WER
    ("Whisper, no biasing", 7.88, 16.47),
    ("Whisper, shortlist in the prompt", 6.79, 11.51),
    ("Whisper + our trie decoder", 3.02, 6.44),
    ("Parakeet-TDT, no boosting", 6.86, 14.62),
    ("Parakeet-TDT + NeMo boosting", 2.09, 5.16),
    ("Parakeet-TDT + NeMo, our shortlist", 2.16, 5.00),
]
W, H = 1200, 675
LEFT, RIGHT, TOP = 400, 90, 170
BAR, GAP_IN, GAP_GRP = 26, 2, 22
XMAX = 18.0
SERIES = [("test-clean", "#257de0"), ("test-other (harder audio)", "#f47230")]


def x(v):
    return LEFT + (W - LEFT - RIGHT) * v / XMAX


def main():
    p = []
    p.append(f'<text x="40" y="56" class="t">Errors on listed names and rare words (B-WER, %)</text>')
    p.append(f'<text x="40" y="90" class="s">LibriSpeech rare-word benchmark, 1,000-entry list per clip; lower is better. '
             f'GPU: Modal A100.</text>')
    lx = 40
    for name, col in SERIES:
        p.append(f'<rect x="{lx}" y="114" width="14" height="14" rx="3" fill="{col}"/>')
        p.append(f'<text x="{lx + 22}" y="126" class="l">{name}</text>')
        lx += 22 + 9.2 * len(name) + 40
    for v in range(0, 19, 3):  # recessive grid
        p.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{TOP - 8}" y2="{H - 40}" class="g"/>')
        p.append(f'<text x="{x(v):.1f}" y="{H - 16}" class="a" text-anchor="middle">{v}</text>')
    y = TOP
    for i, (label, clean, other) in enumerate(ROWS):
        if i == 3:
            y += 10
            p.append(f'<line x1="40" x2="{W - 40}" y1="{y - GAP_GRP / 2 - 5}" y2="{y - GAP_GRP / 2 - 5}" class="sep"/>')
        mid = y + BAR + GAP_IN / 2
        bold = ' font-weight="700"' if ("our" in label or "NeMo" in label) else ""
        p.append(f'<text x="{LEFT - 14}" y="{mid + 6}" class="r" text-anchor="end"{bold}>{label}</text>')
        for j, (v, (_, col)) in enumerate(zip((clean, other), SERIES)):
            yy = y + j * (BAR + GAP_IN)
            w = x(v) - LEFT
            # 4px rounded data-end anchored to the baseline
            p.append(f'<path d="M{LEFT},{yy} h{w - 4:.1f} a4,4 0 0 1 4,4 v{BAR - 8} a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z" '
                     f'fill="{col}"/>')
            p.append(f'<text x="{x(v) + 8:.1f}" y="{yy + BAR - 7}" class="v">{v:.2f}</text>')
        y += 2 * BAR + GAP_IN + GAP_GRP
    p.append(f'<line x1="{LEFT}" x2="{LEFT}" y1="{TOP - 8}" y2="{H - 40}" class="base"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           '<style>text{font-family:"DejaVu Sans",sans-serif;fill:#191919}'
           '.t{font-size:30px;font-weight:700}.s{font-size:18px;fill:#666}.l{font-size:17px}'
           '.r{font-size:18px}.v{font-size:16px}.a{font-size:15px;fill:#666}'
           '.g{stroke:#e6e6e6;stroke-width:1}.base{stroke:#999;stroke-width:1}'
           '.sep{stroke:#d0d0d0;stroke-width:1;stroke-dasharray:4 4}</style>'
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(p) + "</svg>")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bwer_chart.svg").write_text(svg)
    html = OUT / "bwer_chart.html"
    html.write_text(f'<!DOCTYPE html><html><body style="margin:0">{svg}</body></html>')
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={W},{H}", f"--screenshot={OUT / 'bwer_chart.png'}", html.as_uri()],
                   check=True, capture_output=True)
    print(OUT / "bwer_chart.png")


if __name__ == "__main__":
    main()
