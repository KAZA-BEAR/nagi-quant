"""Build the Muse-Glimmer HF card locally. No Hub credentials required."""

import csv
import html
import re
import shutil
import zipfile
from math import cos, pi, sin
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
o = root / "build"
for folder in ("assets", "svg"):
    (o / folder).mkdir(parents=True, exist_ok=True)

subtitles = {
    "EvalPlus": "537 problems   /   3 attempts   /   extended tests",
    "LiveCodeBench": "276 problems   /   Aug 2024 – Feb 2025",
    "Gold · five attempts": "4,520 generations   /   three-task macro average",
    "Gold · three attempts": "2,792 generations   /   E20 shown as a third reference",
    "Out-of-distribution tests": "128 scored responses   /   64 additional leakage probes",
    "RULER": "189 cases   /   13 tasks   /   4 task families",
    "IFEval": "529 prompts   /   Google instruction following",
    "Language modeling": "WikiText-2 perplexity   /   64 chunks per KL dataset",
    "BF16 fidelity": "val_128   /   131K tokens   /   KL divergence",
    "FineWeb-Edu tails": "val_128   /   distribution of token-level errors",
    "Long sequences": "val_long_2048   /   56 sequences   /   107.5K tokens",
}
groups = {key: [] for key in subtitles}
with (root / "metrics.csv").open(encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for title, k, x, y, difference, unit, e in reader:
        if unit != ("pp" if list(groups).index(title) < 7 else "%"):
            raise ValueError(k)
        groups[title].append((k, x, y, float(difference), *([e] if e else [])))
panels = [
    (name, subtitles[name], rows, "pp" if i < 7 else "%")
    for i, (name, rows) in enumerate(groups.items())
]
if [len(rows) for rows in groups.values()] != [6, 4, 5, 5, 3, 8, 4, 4, 8, 4, 4]:
    raise ValueError(
        "Check suite lengths and overview indices before changing the card layout."
    )
pw = sync_playwright().start()
b = pw.chromium.launch(
    channel="chrome"
    if shutil.which("google-chrome") or Path("/Applications/Google Chrome.app").exists()
    else "chromium"
)
p = b.new_page(device_scale_factor=1)


def t(
    x, y, v, size=18, c="#091621", w=500, align="start", space=0, font="Helvetica Neue"
):
    return f'<text x="{x}" y="{y}" font-family="{font},Arial" font-size="{size}" font-weight="{w}" fill="{c}" letter-spacing="{space}" text-anchor="{align}">{html.escape(str(v))}</text>'


def r(x, y, w, h, c, rad=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{rad}"/>'


def dot(x, y, a, c):
    return f'<circle cx="{x}" cy="{y}" r="{a}" fill="{c}"/>'


def save(name, h, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="1600" height="{2 * h}">'
        + body
        + "</svg>"
    )
    (o / "svg" / f"{name}.svg").write_text(svg)
    p.set_viewport_size({"width": 1600, "height": h * 2})
    p.set_content("<style>body{margin:0}</style>" + svg)
    p.screenshot(path=str(o / f"assets/{name}.png"), omit_background=True)


fg = "#101f39"
blue = "#1647aa"
red = "#b03c22"
mut = "#4d5a6c"
line = "#c8cbd0"
bg = "#faf8f1"


def ser(x, y, v, size, c=fg, align="start", w=400):
    return t(x, y, v, size, c, w, align, -0.035 * size, "Baskerville")


def label(x, y, v, c=fg, align="start"):
    return t(x, y, v, 14, c, 600, align, 1.65)


def cover():
    a = (
        r(0, 0, 800, 480, bg)
        + r(28, 22, 744, 3, fg)
        + label(28, 53, "MUSE-GLIMMER   1.5    /    30B")
        + label(772, 53, "QUANTIZATION     ·     E22-S2", fg, "end")
        + r(28, 68, 744, 1, fg)
    )
    a += ser(20, 205, "NAGI", 146) + ser(377, 153, "v2", 48, blue)
    a += t(31, 251, "10.0346 GiB   /   IQ2_XXS   /   3.095 bpw", 20, fg, 500) + t(
        31, 285, "Mixed-precision GGUF for llama.cpp", 19, mut, 400
    )
    for i in range(52):
        u = i / 51
        theta = 0.35 + u * pi * 0.69
        for j in range(2):
            pts = []
            for x, y in [(-98, -69), (-2, -69), (-2, 69), (-98, 69)]:
                x = x if not j else -x
                pts.append(
                    f"{633 + x * cos(theta) - y * sin(theta):.2f},{267 - 135 * u + 0.38 * (x * sin(theta) + y * cos(theta)):.2f}"
                )
            a += f'<polygon points="{" ".join(pts)}" stroke="{blue if j else fg}" stroke-width="1.1" fill="{bg}" fill-opacity=".18"/>'
    a += r(28, 327, 744, 1, fg)
    for x, n, k in [
        (30, "95.42%", "Gold avg@5"),
        (218, "−8.2%", "EvalPlus tokens"),
        (411, "+7.81 pp", "Held-out code"),
        (608, "−14.2%", "Composite KL"),
    ]:
        a += ser(x, 385, n, 44, blue) + t(x, 417, k, 18, fg)
    a += t(
        30,
        457,
        "Changes relative to Unsloth UD-IQ2_XXS   ·   pp = percentage points",
        16,
        mut,
        400,
    )
    save("cover", 480, a)


cover()


def head(h, no, name, sub):
    return (
        r(0, 0, 800, h, bg)
        + r(26, 20, 748, 2, fg)
        + label(27, 52, no, blue)
        + ser(26, 100, name, 42)
        + t(26, 135, sub, 18, mut, 400)
    )


slate = "#69758a"
ochre = "#94611e"


def legend(multi=False):
    a = ""
    for x, k, c in [(28, "NAGI v2", blue), (157, "Unsloth UD-IQ2_XXS", slate)] + (
        [(423, "NAGI E20", ochre)] if multi else []
    ):
        a += r(x, 157, 17, 13, c) + t(x + 25, 170, k, 18, fg, 500)
    return a


def val(x):
    return float(x.rstrip("%").replace(",", ""))


def overview():
    global alt
    sections = [
        (
            "Coding ↑",
            [
                (1, 1, "EvalPlus · pass@3"),
                (1, 0, "EvalPlus · avg@3"),
                (2, 0, "LiveCodeBench"),
                (3, 1, "HumanEval · avg@5"),
            ],
        ),
        (
            "Reasoning & format ↑",
            [
                (3, 2, "MMLU-Pro STEM · avg@5"),
                (3, 3, "MATH-500 · avg@5"),
                (3, 4, "Strict JSON"),
                (7, 0, "IFEval · strict prompt"),
            ],
        ),
        (
            "Gold & RULER ↑",
            [
                (3, 0, "Gold · avg@5"),
                (4, 0, "Gold · avg@3"),
                (4, 1, "Gold · maj@3"),
                (6, 0, "RULER · 4K–16K"),
            ],
        ),
        (
            "Held-out & context ↑",
            [
                (5, 0, "Combined · 128"),
                (5, 1, "MBPP+ · 64"),
                (5, 2, "AIME / Olympiad · 64"),
                (6, 3, "RULER · 16K only"),
            ],
        ),
        (
            "Language modeling ↓",
            [
                (8, 0, "WikiText-2 · perplexity"),
                (8, 1, "WikiText-2 · KL"),
                (8, 2, "C4 · KL"),
                (8, 3, "Maximum KL"),
            ],
        ),
        (
            "BF16 fidelity ↓",
            [
                (9, 0, "Composite KL"),
                (9, 1, "Mean KL · val_128"),
                (11, 0, "Mean KL · long"),
                (11, 3, "Maximum KL · long"),
            ],
        ),
    ]
    a = (
        head(
            1428,
            "FIG. 01    /    MUSE-GLIMMER 1.5 30B",
            "NAGI v2 at a glance",
            "Paired scores   ·   ↑ higher is better   ·   ↓ lower is better",
        )
        + legend()
    )
    alt = "NAGI v2 vs Unsloth UD-IQ2_XXS. "
    for i, (name, items) in enumerate(sections):
        x = 28 + 385 * (i % 2)
        y = 199 + (i // 2) * 329
        a += r(x, y, 358, 1.5, fg) + ser(x, y + 34, name, 28)
        for j, (idx, n, k) in enumerate(items):
            _, u, v, d, *_ = panels[idx - 1][2][n]
            alt += f"{k} {u} vs {v}. "
            Y = y + 63 + 68 * j
            higher = idx < 8
            a += t(x, Y, k, 17, fg, 600) + t(
                x + 357,
                Y,
                fmt(d, not higher) + (" pp" if higher else ""),
                16,
                mut,
                500,
                "end",
            )
            for m, (z, c) in enumerate([(u, blue), (v, slate)]):
                width = 254 * val(z) / (100 if higher else max(val(u), val(v)))
                a += (
                    r(x, Y + 10 + m * 18, 254, 10, "#e6e5e0")
                    + r(x, Y + 10 + m * 18, width, 10, c)
                    + t(
                        x + 357,
                        Y + 21 + m * 18,
                        z,
                        17,
                        c if not m else fg,
                        600 if not m else 400,
                        "end",
                    )
                )
    a += r(0, 1193, 800, 153, fg) + label(28, 1223, "FOOTPRINT & GENERATION", bg)
    for x, k, v, d in [
        (28, "File size", "10.0346 GiB", "vs 10.0029 GiB"),
        (233, "EvalPlus tokens", "−8.2%", "vs Unsloth"),
        (420, "Gold tokens", "1,751,911", "vs 1,774,294"),
        (612, "Gold loops", "4 vs 1", "4,520 runs"),
    ]:
        a += (
            t(x, 1259, k, 17, bg)
            + ser(x, 1296, v, 30, bg)
            + t(x, 1325, d, 16, "#ccd8f2")
        )
    a += t(
        28,
        1378,
        "Accuracy bars span 0–100%. Other bars start at zero and scale within each pair.",
        17,
        fg,
        400,
    ) + t(
        28,
        1405,
        "Differences compare NAGI v2 with Unsloth. Gold token and loop counts use n = 5.",
        17,
        fg,
        400,
    )
    save("paired", 1428, a)


def fmt(d, rel):
    return (f"{d:+.2f}".replace("-", "−") if d else "0.00") + ("%" if rel else "")


overview()


def plot(i, number):
    name, sub, rows, unit = panels[i - 1]
    rel = unit == "%"
    multi = i == 4
    step = 114 if multi else 90
    h = 226 + len(rows) * step
    a = head(
        h, f"FIG. {number:02}    /    " + ("FIDELITY" if rel else "ACCURACY"), name, sub
    ) + legend(multi)
    a += t(
        773, 170, "Lower is better" if rel else "Higher is better", 17, mut, 500, "end"
    )
    for j, (k, x, y, d, *e) in enumerate(rows):
        Y = 212 + j * step
        a += t(28, Y, k, 21, fg, 600) + t(
            772, Y, fmt(d, rel) + ("" if rel else " pp"), 19, mut, 500, "end"
        )
        for m, z in enumerate([x, y] + e):
            c = [blue, slate, ochre][m]
            w = 613 * val(z) / (max(val(x), val(y)) if rel else 100)
            a += (
                r(28, Y + 12 + m * 23, 613, 15, "#e7e6e0")
                + r(28, Y + 12 + m * 23, w, 15, c)
                + t(
                    772,
                    Y + 26 + m * 23,
                    z,
                    20,
                    blue if m == 0 else fg,
                    600 if not m else 400,
                    "end",
                )
            )
    a += t(
        28,
        h - 19,
        (
            "Zero-based scale per pair. Relative change vs Unsloth."
            if rel
            else "Scale 0–100%. Differences in percentage points for NAGI v2 vs Unsloth."
        ),
        16,
        mut,
        400,
    )
    save(f"fig{i}", h, a)


def ood():
    a = (
        r(0, 0, 800, 430, fg)
        + label(30, 44, "FIG. 08    /    HELD-OUT TESTS", "#abcbff")
        + ser(28, 99, "Code and mathematics", 42, bg)
    )
    a += t(
        30, 141, "NAGI v2  83.59%     /     Unsloth  81.25%     /     +2.34 pp", 20, bg
    )
    for j, (k, ns, c, change) in enumerate(
        [
            ("MBPP+ code", [61, 56], "#91d6ff", "+7.81 pp"),
            ("AIME / Olympiad", [46, 48], "#ffab8b", "−3.12 pp"),
        ]
    ):
        x = 30 + 380 * j
        a += (
            r(x, 170, 350, 1, "#8796aa")
            + t(x, 207, k, 21, bg)
            + t(x + 349, 207, change, 20, c, 600, "end")
        )
        for l, n in enumerate(ns):
            y = 244 + l * 93
            a += t(x, y, ["NAGI v2", "Unsloth"][l], 17, bg) + t(
                x + 348, y, f"{n}/64    {n / 64:.2%}", 17, bg, 500, "end"
            )
            for m in range(64):
                a += dot(
                    x + 6 + m % 16 * 22.25,
                    y + 17 + m // 16 * 14,
                    5,
                    ["#91d6ff", "#faf8f1"][l] if m < n else "#42526b",
                )
    save("fig5", 430, a)


ood()
order = [1, 2, 6, 7, 3, 4, 5, 8, 9, 10, 11]
for n, i in enumerate(order, 2):
    if i != 5:
        plot(i, n)
a = head(
    368,
    "FIG. 13    /    DISTILLATION",
    "Effect of additional distillation",
    "E22-S2   →   E22-3A after 96 OPKL steps",
)
for j, (name, n1, n2, delta, c) in enumerate(
    [
        ("Composite KL", "0.1289", "0.1259", "−0.0030", blue),
        ("Held-out accuracy", "83.59%", "79.69%", "−3.91 pp", red),
        ("Held-out code", "95.31%", "87.50%", "−7.81 pp", red),
    ]
):
    x = 26 + 255 * j
    a += (
        r(x, 165, 233, 1, mut)
        + t(x, 198, name, 20, fg, 600)
        + ser(x, 265, delta, 47, c)
        + t(x, 309, n1 + "  →  " + n2, 19, fg)
        + t(
            x, 338, ["Closer to BF16", "5 fewer correct", "5 fewer correct"][j], 17, mut
        )
    )
save("decision", 368, a)


def img(i):
    title0, _sub, rows, _unit = panels[i - 1]
    alt = (
        title0
        + ". NAGI v2 vs Unsloth. "
        + "; ".join(
            f"{k} {x} vs {y}" + (" and E20 " + e[0] if e else "")
            for k, x, y, d, *e in rows
        )
    )
    return f"![{alt}](assets/fig{i}.png)"


md = (
    (root / "card.md.in")
    .read_text(encoding="utf-8")
    .replace("{{paired}}", "![" + alt + "](assets/paired.png)")
)
for i in order:
    md = md.replace("{{fig" + str(i) + "}}", img(i))
files = re.findall(r"\]\((assets/[^)]+\.png)\)", md)
if len(set(files)) != 14 or "{{fig" in md:
    raise ValueError("Check image references in card.md.in")
(o / "README.md").write_text(md, encoding="utf-8")
with zipfile.ZipFile(o / "card.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for name in ["README.md", *files]:
        archive.write(o / name, name)
body = markdown.markdown(
    md.split("---\n", 2)[2].replace("<details>", '<details markdown="1">'),
    extensions=["fenced_code", "md_in_html"],
)
body = re.sub(
    "<h2>(.*?)</h2>",
    lambda m: (
        '<h2 id="'
        + re.sub("[^a-z0-9 -]", "", m[1].lower()).replace(" ", "-")
        + '">'
        + m[1]
        + "</h2>"
    ),
    body,
)
page = (
    """<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>NAGI v2 • model card</title><style>
body{margin:20px auto;max-width:850px;padding:0 18px 64px;color:#23324a;font:17px/1.6 system-ui;overflow-wrap:anywhere}
img{max-width:100%;vertical-align:middle}pre{overflow:auto;background:#f5f5f5;padding:12px}a{color:#1647aa}
</style><main>"""
    + body
    + "</main></html>"
)
(o / "index.html").write_text(page, encoding="utf-8")
p.route("https://**", lambda route: route.abort())
p.goto((o / "index.html").as_uri())
for width in (390, 940):
    p.set_viewport_size({"width": width, "height": 900})
    if not p.evaluate("""() => document.documentElement.scrollWidth <= innerWidth &&
 [...document.querySelectorAll('img[src^="assets/"]')].filter(i=>i.naturalWidth===1600).length===14"""):
        raise RuntimeError(f"Preview failed at {width}px")
print(b.version, o / "index.html")
b.close()
pw.stop()
