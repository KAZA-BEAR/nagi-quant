"""Build the Muse-Glimmer HF card locally (NAGI v3 Omega 4.49 + NAGI-VCQ 2.38 + NAGI v2 3.095). No Hub credentials required."""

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

# ---------------------------------------------------------------------------
# Load NAGI v2 (3.095 bpw) metrics snapshot
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Load NAGI v3 Omega (4.49 bpw Near-Lossless) metrics snapshot
# ---------------------------------------------------------------------------
groups_45: dict[str, list[tuple]] = {}
with (root / "metrics_4p50.csv").open(encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for title, k, x, y, difference, unit in reader:
        groups_45.setdefault(title, []).append((k, x, y, float(difference), unit))

# ---------------------------------------------------------------------------
# Load NAGI-VCQ (2.381 bpw Sub-8 GiB) metrics snapshot
# ---------------------------------------------------------------------------
groups_238: dict[str, list[tuple]] = {}
with (root / "metrics_2p38.csv").open(encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for title, k, x, y, difference, unit, ref10 in reader:
        groups_238.setdefault(title, []).append((k, x, y, float(difference), unit, ref10))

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
slate = "#69758a"
ochre = "#94611e"


def ser(x, y, v, size, c=fg, align="start", w=400):
    return t(x, y, v, size, c, w, align, -0.035 * size, "Baskerville")


def label(x, y, v, c=fg, align="start"):
    return t(x, y, v, 14, c, 600, align, 1.65)


def val(x):
    return float(x.rstrip("%").replace(",", ""))


def fmt(d, rel):
    return (f"{d:+.2f}".replace("-", "−") if d else "0.00") + ("%" if rel else "")


def fmt1(d, rel):
    if not d:
        return "0.0%" if rel else "0.00"
    if rel:
        return f"{d:+.1f}%".replace("-", "−")
    return f"{d:+.2f}".replace("-", "−")


def head(h, no, name, sub):
    return (
        r(0, 0, 800, h, bg)
        + r(26, 20, 748, 2, fg)
        + label(27, 52, no, blue)
        + ser(26, 100, name, 42)
        + t(26, 135, sub, 18, mut, 400)
    )


def legend(multi=False, labels=None):
    if labels is None:
        items = [(28, "NAGI v2", blue), (157, "Unsloth UD-IQ2_XXS", slate)] + (
            [(423, "NAGI E20", ochre)] if multi else []
        )
    else:
        items = labels
    a = ""
    for x, k, c in items:
        a += r(x, 157, 17, 13, c) + t(x + 25, 170, k, 18, fg, 500)
    return a


def cover():
    a = (
        r(0, 0, 800, 480, bg)
        + r(28, 22, 744, 3, fg)
        + label(28, 53, "MUSE-GLIMMER   1.5    /    30B")
        + label(772, 53, "4.49  ·  3.09  ·  2.38 BPW", fg, "end")
        + r(28, 68, 744, 1, fg)
    )
    a += ser(20, 205, "NAGI", 146) + ser(377, 153, "v3", 48, blue)
    a += t(31, 251, "14.57 GiB (Omega)   ·   10.03 GiB (v2)   ·   7.72 GiB (VCQ)", 17.5, fg, 500) + t(
        31, 285, "Three stock-GGUF flagship tiers for unmodified llama.cpp", 18.5, mut, 400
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
        (30, "−70.7%", "BF16 KL (3.4×)"),
        (218, "+0.89%", "WT2 PPL vs BF16"),
        (411, "+4.48 pp", "LiveCodeBench"),
        (608, "7.72 GiB", "Sub-8 GiB VCQ"),
    ]:
        a += ser(x, 385, n, 44, blue) + t(x, 417, k, 18, fg)
    a += t(
        30,
        457,
        "v3 Omega 4.49 vs Unsloth Q4_K_XL (−44.5 MiB)   ·   v2 3.095 & Sub-8 GiB NAGI-VCQ 2.38 below",
        15.2,
        mut,
        400,
    )
    save("cover", 480, a)


cover()


def lineup():
    # 3-Tier visual decision guide + shared Size-to-Quality ladder (800 x 1016 -> 1600 x 2032)
    h = 1016
    a = head(
        h,
        "OVERVIEW    /    THREE FLAGSHIP STOCK-GGUF TIERS",
        "Choose your build",
        "Unmodified llama.cpp · 0 OPKL · 0 custom kernels · mmproj & DFlash-2 compatible",
    )
    cards = [
        {
            "accent": blue,
            "kicker": "TIER 1 · NEAR-LOSSLESS",
            "name": "NAGI v3 Omega",
            "size": "14.57 GiB",
            "bpw": "4.492 bpw",
            "hw1": "16–24 GB VRAM",
            "hw2": "24–32 GB unified memory",
            "rows": [
                ("WT2 PPL (BF16 6.71)", "6.7686", blue),
                ("val_128 mean KL", "0.0190", blue),
                ("EvalPlus+ pass@3", "87.43%", fg),
                ("LiveCodeBench", "88.56%", blue),
            ],
            "vs": "vs Unsloth Q4_K_XL (−44.5 MiB)",
            "win": "2.8×–5.7× lower KL · 3/3 Crown",
            "tag": "0 loops / 2,635 gens",
        },
        {
            "accent": fg,
            "kicker": "TIER 2 · BALANCED 2-BIT",
            "name": "NAGI v2",
            "size": "10.03 GiB",
            "bpw": "3.095 bpw",
            "hw1": "12–16 GB VRAM",
            "hw2": "16 GB unified memory",
            "rows": [
                ("WT2 PPL (BF16 6.71)", "7.1419", fg),
                ("val_128 mean KL", "0.0686", fg),
                ("EvalPlus+ pass@3", "88.64%", blue),
                ("Gold n=5 · OOD", "95.4% / 83.6%", fg),
            ],
            "vs": "vs Unsloth IQ2_XXS (+32 MiB)",
            "win": "Leads EvalPlus, LCB, Gold, OOD",
            "tag": "0 ext loops · −8.2% tokens",
        },
        {
            "accent": ochre,
            "kicker": "TIER 3 · SUB-8 GiB VCQ",
            "name": "NAGI-VCQ",
            "size": "7.72 GiB",
            "bpw": "2.381 bpw",
            "hw1": "10–12 GB VRAM",
            "hw2": "RTX 3060/4070 · 16 GB Mac 16K",
            "rows": [
                ("WT2 PPL (BF16 6.71)", "8.5054", ochre),
                ("val_128 mean KL", "0.2144", ochre),
                ("HumanEval+ pass@3", "96.93%", blue),
                ("EvalPlus+ pass@3", "88.37%", blue),
            ],
            "vs": "vs AtomicChat 7.40 (+323 MiB)",
            "win": "15/15 fidelity · 7–0 HE+ (p=.016)",
            "tag": "2.67× fewer errs · #1 pass@3",
        },
    ]
    for idx, c in enumerate(cards):
        x = 26 + idx * 256
        w = 236
        a += (
            f'<rect x="{x}" y="160" width="{w}" height="398" fill="#f3f0e6" stroke="#dad7cc" stroke-width="1"/>'
            + r(x, 160, w, 4, c["accent"])
            + t(x + 14, 187, c["kicker"], 11.5, c["accent"], 700, "start", 1.1)
            + ser(x + 14, 220, c["name"], 25, fg)
            + ser(x + 14, 260, c["size"], 31, c["accent"])
            + t(x + w - 14, 258, c["bpw"], 13.5, mut, 500, "end")
            + r(x + 14, 274, w - 28, 1, "#d5d2c8")
            + t(x + 14, 297, c["hw1"], 14, fg, 600)
            + t(x + 14, 316, c["hw2"], 12.5, mut, 400)
            + r(x + 14, 330, w - 28, 1, "#d5d2c8")
        )
        for j, (lbl, v_str, vc) in enumerate(c["rows"]):
            ry = 355 + j * 31
            a += t(x + 14, ry, lbl, 12.5, mut, 400) + t(
                x + w - 14, ry, v_str, 14, vc, 600, "end"
            )
        a += (
            r(x + 14, 474, w - 28, 1, "#d5d2c8")
            + t(x + 14, 497, c["vs"], 12.5, fg, 600)
            + t(x + 14, 517, c["win"], 12.2, mut, 400)
            + t(x + 14, 540, c["tag"], 12.5, c["accent"], 600)
        )

    a += (
        r(26, 582, 748, 1.5, fg)
        + ser(26, 617, "Size-to-quality ladder across all three tiers", 26, fg)
    )
    for lx, lk, lc in [
        (26, "v3 Omega (14.57 GiB)", blue),
        (210, "v2 (10.03 GiB)", fg),
        (356, "NAGI-VCQ (7.72 GiB)", ochre),
    ]:
        a += r(lx, 634, 15, 11, lc) + t(lx + 21, 645, lk, 14, fg, 500)
    a += t(774, 645, "BF16 = 51.90 GiB · PPL 6.7090", 13.5, mut, 400, "end")

    ladder_panels = [
        (
            26,
            678,
            "File size (GiB ↓ · vs 51.90 GiB BF16)",
            16.0,
            [
                ("14.57 GiB", 14.5655, blue),
                ("10.03 GiB", 10.0346, fg),
                ("7.72 GiB", 7.7195, ochre),
            ],
            None,
        ),
        (
            418,
            678,
            "EvalPlus Overall+ pass@3 ↑",
            100.0,
            [
                ("87.43%", 87.43, blue),
                ("88.64%", 88.64, fg),
                ("87.50%", 87.50, ochre),
            ],
            None,
        ),
        (
            26,
            786,
            "WikiText-2 perplexity ↓ (BF16 = 6.71)",
            10.0,
            [
                ("6.7686", 6.7686, blue),
                ("7.1419", 7.1419, fg),
                ("8.5054", 8.5054, ochre),
            ],
            6.7090,
        ),
        (
            418,
            786,
            "Google IFEval strict prompt ↑",
            100.0,
            [
                ("91.47%", 91.47, blue),
                ("90.17%", 90.17, fg),
                ("88.89%", 88.89, ochre),
            ],
            None,
        ),
    ]
    bar_w = 262
    for px, py, ptitle, vmax, bars, ref_v in ladder_panels:
        a += t(px, py, ptitle, 15.5, fg, 600)
        for j, (v_lbl, v_num, bc) in enumerate(bars):
            by = py + 14 + j * 21
            bw = bar_w * min(v_num, vmax) / vmax
            a += (
                r(px, by, bar_w, 11, "#e6e5e0")
                + r(px, by, bw, 11, bc)
                + t(px + 356, by + 11, v_lbl, 15, bc if j != 1 else fg, 600, "end")
            )
        if ref_v is not None:
            rx = px + bar_w * ref_v / vmax
            a += f'<line x1="{rx:.1f}" y1="{py + 10}" x2="{rx:.1f}" y2="{py + 72}" stroke="{red}" stroke-width="1.4" stroke-dasharray="3,2"/>'

    a += r(0, 892, 800, 82, fg)
    for x, k, v in [
        (28, "Architecture", "731 tensors · 27.855B"),
        (232, "Distillation", "0 OPKL · 0 kernels"),
        (424, "K/V protection", "104/104 ≥ Q4_K"),
        (606, "Formal proofs", "22 Lean 4 · 282 thm"),
    ]:
        a += t(x, 922, k, 13, "#abcbff", 600) + t(x, 951, v, 17, bg, 600)

    a += t(
        26,
        1002,
        "Paired runs on each tier's primary split (NAGI-VCQ: 87.50% / 88.89% vs 10G; 88.37% / 89.32% vs AtomicChat).",
        12.8,
        mut,
        400,
    )
    save("lineup", h, a)


lineup()


# ---------------------------------------------------------------------------
# NAGI v3 Omega 4.49 bpw figures (FIG. 01 – FIG. 05)
# ---------------------------------------------------------------------------
def _row45(suite, idx):
    return groups_45[suite][idx]


def omega45_overview():
    sections = [
        (
            "Coding ↑",
            [
                ("EvalPlus", 0, "EvalPlus · avg@3"),
                ("EvalPlus", 1, "EvalPlus · pass@3"),
                ("EvalPlus", 2, "HumanEval+ · avg@3"),
                ("LiveCodeBench", 0, "LiveCodeBench · 201"),
            ],
        ),
        (
            "Hard code & format ↑",
            [
                ("LiveCodeBench", 3, "LiveCodeBench · Hard"),
                ("IFEval", 0, "IFEval · strict prompt"),
                ("IFEval", 2, "IFEval · strict inst."),
                ("Out-of-distribution tests", 1, "OOD AIME / Olympiad"),
            ],
        ),
        (
            "Top-1 match & OOD ↑",
            [
                ("Top-1 BF16 agreement", 0, "WikiText-2 · Top-1"),
                ("Top-1 BF16 agreement", 1, "C4 · Top-1"),
                ("Out-of-distribution tests", 0, "OOD Combined · 128"),
                ("Out-of-distribution tests", 2, "OOD MBPP+ code · 64"),
            ],
        ),
        (
            "Language modeling ↓",
            [
                ("Language modeling", 0, "WikiText-2 · perplexity"),
                ("Language modeling", 1, "WikiText-2 · KL"),
                ("Language modeling", 2, "C4 · KL"),
                ("Language modeling", 3, "WT2 · Maximum KL"),
            ],
        ),
        (
            "BF16 fidelity · val_128 ↓",
            [
                ("BF16 fidelity", 0, "Overall mean KL"),
                ("BF16 fidelity", 1, "FineWeb-Edu"),
                ("BF16 fidelity", 2, "College / grad STEM"),
                ("BF16 fidelity", 3, "Harmony math"),
            ],
        ),
        (
            "Harmony & tails ↓",
            [
                ("BF16 fidelity", 4, "Harmony code"),
                ("BF16 fidelity", 5, "Science / chat / JSON"),
                ("BF16 fidelity", 6, "val_128 · 99th pct KL"),
                ("Language modeling", 4, "C4 · Maximum KL"),
            ],
        ),
    ]
    a = head(
        1428,
        "FIG. 01    /    NEAR-LOSSLESS 4.49 BPW",
        "NAGI v3 Omega at a glance",
        "Paired scores vs Unsloth UD-Q4_K_XL   ·   ↑ higher is better   ·   ↓ lower is better",
    ) + legend(labels=[(28, "NAGI v3 Omega 4.49", blue), (252, "Unsloth UD-Q4_K_XL", slate)])
    alt_parts = ["NAGI v3 Omega 4.49 bpw vs Unsloth UD-Q4_K_XL."]
    for i, (name, items) in enumerate(sections):
        x = 28 + 385 * (i % 2)
        y = 199 + (i // 2) * 329
        a += r(x, y, 358, 1.5, fg) + ser(x, y + 34, name, 28)
        for j, (suite, idx, k) in enumerate(items):
            _, u, v, d, unit = _row45(suite, idx)
            alt_parts.append(f"{k} {u} vs {v}.")
            Y = y + 63 + 68 * j
            higher = unit == "pp"
            dstr = (fmt(d, False) + " pp") if higher else fmt1(d, True)
            a += t(x, Y, k, 17, fg, 600) + t(
                x + 357, Y, dstr, 16, mut, 500, "end"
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
    a += r(0, 1193, 800, 153, fg) + label(28, 1223, "FOOTPRINT & GENERATION  ·  4.49 BPW", bg)
    for x, k, v, d in [
        (28, "File size", "14.5655 GiB", "−44.5 MiB vs Unsloth"),
        (233, "LCB throughput", "341 tok/s", "vs 248 tok/s (284 vs 204)"),
        (445, "Total loops", "0 vs 3", "2,635 generations"),
        (612, "BF16 PPL gap", "−68.5%", "3.18× closer to BF16"),
    ]:
        a += (
            t(x, 1259, k, 17, bg)
            + ser(x, 1296, v, 30, bg)
            + t(x, 1325, d, 15, "#ccd8f2")
        )
    a += t(
        28,
        1378,
        "Accuracy and Top-1 bars span 0–100%. Perplexity and KL bars start at zero per pair.",
        16.5,
        fg,
        400,
    ) + t(
        28,
        1405,
        "NAGI v3 Omega packs 104 Q8_0 KV + 21 Q6_K + gauges + CDQ; Unsloth Q4_K_XL is uniform Q4_K.",
        15.5,
        fg,
        400,
    )
    save("omega45_paired", 1428, a)
    return " ".join(alt_parts)


alt_omega45_paired = omega45_overview()


def omega45_bench():
    rows = [
        ("EvalPlus · Overall+ avg@3 (541)", *_row45("EvalPlus", 0)[1:4]),
        ("EvalPlus · Overall+ pass@3 (541)", *_row45("EvalPlus", 1)[1:4]),
        ("EvalPlus · HumanEval+ avg@3 (164)", *_row45("EvalPlus", 2)[1:4]),
        ("EvalPlus · MBPP+ avg@3 (377)", *_row45("EvalPlus", 4)[1:4]),
        ("LiveCodeBench · Overall (201 paired)", *_row45("LiveCodeBench", 0)[1:4]),
        ("LiveCodeBench · Easy (57)", *_row45("LiveCodeBench", 1)[1:4]),
        ("LiveCodeBench · Medium (72)", *_row45("LiveCodeBench", 2)[1:4]),
        ("LiveCodeBench · Hard (72)", *_row45("LiveCodeBench", 3)[1:4]),
        ("IFEval · Prompt strict (539)", *_row45("IFEval", 0)[1:4]),
        ("IFEval · Prompt loose (539)", *_row45("IFEval", 1)[1:4]),
        ("IFEval · Instruction strict (539)", *_row45("IFEval", 2)[1:4]),
        ("IFEval · Instruction loose (539)", *_row45("IFEval", 3)[1:4]),
    ]
    step = 86
    h = 226 + len(rows) * step
    a = head(
        h,
        "FIG. 02    /    ACCURACY  ·  4.49 BPW",
        "External benchmarks",
        "EvalPlus (541)   /   LiveCodeBench (201 paired)   /   IFEval (539)",
    ) + legend(labels=[(28, "NAGI v3 Omega 4.49", blue), (252, "Unsloth UD-Q4_K_XL", slate)])
    a += t(773, 170, "Higher is better", 17, mut, 500, "end")
    for j, (k, x, y, d) in enumerate(rows):
        Y = 212 + j * step
        a += t(28, Y, k, 20, fg, 600) + t(
            772, Y, fmt(d, False) + " pp", 18, mut, 500, "end"
        )
        for m, z in enumerate([x, y]):
            c = [blue, slate][m]
            w = 613 * val(z) / 100
            a += (
                r(28, Y + 12 + m * 22, 613, 14, "#e7e6e0")
                + r(28, Y + 12 + m * 22, w, 14, c)
                + t(
                    772,
                    Y + 25 + m * 22,
                    z,
                    19,
                    blue if m == 0 else fg,
                    600 if not m else 400,
                    "end",
                )
            )
    a += t(
        28,
        h - 19,
        "Scale 0–100%. LCB completed 284/335 (NAGI) vs 204/335 (Unsloth) in 1,500s; scored on 201 paired items.",
        14.5,
        mut,
        400,
    )
    save("omega45_bench", h, a)


omega45_bench()


def omega45_ood():
    a = (
        r(0, 0, 800, 444, fg)
        + label(30, 44, "FIG. 03    /    HELD-OUT TESTS  ·  4.49 BPW", "#abcbff")
        + ser(28, 99, "Code and mathematics", 42, bg)
    )
    a += t(
        30,
        141,
        "NAGI v3 Omega  80.47% (103/128)   /   Unsloth Q4_K_XL  81.25% (104/128)   /   −0.78 pp",
        18.5,
        bg,
    )
    for j, (k, ns, c, change) in enumerate(
        [
            ("AIME / Olympiad math", [46, 45], "#91d6ff", "+1.56 pp"),
            ("MBPP+ code", [57, 59], "#ffab8b", "−3.12 pp"),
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
            a += t(x, y, ["NAGI v3 Omega", "Unsloth Q4_K_XL"][l], 17, bg) + t(
                x + 348, y, f"{n}/64    {n / 64:.2%}", 17, bg, 500, "end"
            )
            for m in range(64):
                a += dot(
                    x + 6 + m % 16 * 22.25,
                    y + 17 + m // 16 * 14,
                    5,
                    ["#91d6ff", "#faf8f1"][l] if m < n else "#42526b",
                )
    a += t(
        30,
        426,
        "192/192 complete (incl. 64 probes)   ·   0 loops   ·   Truncations: 3 vs 5   ·   Math: 1,273 vs 1,382 tok (−7.9%)",
        14,
        "#ccd8f2",
        400,
    )
    save("omega45_ood", 444, a)


omega45_ood()


def omega45_fidelity():
    rows = [
        ("WikiText-2 · Perplexity (BF16 = 6.7090)", *_row45("Language modeling", 0)[1:4]),
        ("WikiText-2 · Mean KL (64 chunks)", *_row45("Language modeling", 1)[1:4]),
        ("WikiText-2 · Maximum KL", *_row45("Language modeling", 3)[1:4]),
        ("C4 · Mean KL (64 chunks)", *_row45("Language modeling", 2)[1:4]),
        ("C4 · Maximum KL", *_row45("Language modeling", 4)[1:4]),
        ("val_128 · Overall mean KL (131K tokens)", *_row45("BF16 fidelity", 0)[1:4]),
        ("val_128 · FineWeb-Edu", *_row45("BF16 fidelity", 1)[1:4]),
        ("val_128 · College / grad STEM", *_row45("BF16 fidelity", 2)[1:4]),
        ("val_128 · Harmony math (5.67× lower)", *_row45("BF16 fidelity", 3)[1:4]),
        ("val_128 · Harmony code (2.95× lower)", *_row45("BF16 fidelity", 4)[1:4]),
        ("val_128 · Science / chat / JSON (3.02× lower)", *_row45("BF16 fidelity", 5)[1:4]),
        ("val_128 · 99th percentile KL", *_row45("BF16 fidelity", 6)[1:4]),
        ("val_128 · Single-token max KL (Harmony code)", *_row45("BF16 fidelity", 7)[1:4]),
    ]
    step = 84
    h = 250 + len(rows) * step
    a = head(
        h,
        "FIG. 04    /    FIDELITY  ·  4.49 BPW",
        "BF16 fidelity & language modeling",
        "WikiText-2, C4, and val_128 (131K tokens)   ·   2.8× to 5.7× lower KL across every domain",
    ) + legend(labels=[(28, "NAGI v3 Omega 4.49", blue), (252, "Unsloth UD-Q4_K_XL", slate)])
    a += t(773, 170, "Lower is better", 17, mut, 500, "end")
    for j, (k, x, y, d) in enumerate(rows):
        Y = 212 + j * step
        dc = red if d > 0 else mut
        a += t(28, Y, k, 19.5, fg, 600) + t(
            772, Y, fmt1(d, True), 18, dc, 600 if d > 0 else 500, "end"
        )
        mx = max(val(x), val(y))
        for m, z in enumerate([x, y]):
            c = [blue, slate][m]
            w = 613 * val(z) / mx
            a += (
                r(28, Y + 12 + m * 22, 613, 14, "#e7e6e0")
                + r(28, Y + 12 + m * 22, w, 14, c)
                + t(
                    772,
                    Y + 25 + m * 22,
                    z,
                    19,
                    blue if m == 0 else fg,
                    600 if not m else 400,
                    "end",
                )
            )
    a += t(
        28,
        h - 42,
        "Zero-based scale per pair. Relative change vs Unsloth UD-Q4_K_XL.",
        15,
        mut,
        400,
    ) + t(
        28,
        h - 19,
        "Exact Top-1 BF16 match: 94.34% vs 90.88% (WikiText-2) and 94.45% vs 89.80% (C4).",
        15,
        mut,
        400,
    )
    save("omega45_fidelity", h, a)


omega45_fidelity()


def omega45_3p095_ablation():
    a = head(
        396,
        "FIG. 05    /    2-BIT ABLATION",
        "Why NAGI v2 remains the 3.095 bpw flagship",
        "NAGI v2 (E22-S2)   →   NAGI v3 Omega at 3.095 bpw (same 10.0346 GiB size)",
    )
    for j, (name, n1, n2, delta, sub, c) in enumerate(
        [
            ("WikiText-2 PPL", "7.1419", "7.1359", "−0.0060", "New 2-bit PPL record", blue),
            ("IFEval strict", "90.17%", "91.48%", "+1.31 pp", "+0.37 pp vs Unsloth", blue),
            ("EvalPlus avg@3", "85.41%", "83.61%", "−1.80 pp", "Prose KLD +8.8% · withheld", red),
        ]
    ):
        x = 26 + 255 * j
        a += (
            r(x, 165, 233, 1, mut)
            + t(x, 198, name, 20, fg, 600)
            + ser(x, 265, delta, 44, c)
            + t(x, 309, n1 + "  →  " + n2, 18.5, fg)
            + t(x, 338, sub, 16, mut)
        )
    a += t(
        26,
        376,
        "Softcap-Fisher shifted 2-bit capacity to Harmony math (−19.2% KL) at code expense. Shipped: v3 Omega 4.49 + v2 3.095.",
        13.5,
        mut,
        400,
    )
    save("omega45_3p095_ablation", 396, a)


omega45_3p095_ablation()


# ---------------------------------------------------------------------------
# NAGI-VCQ 2.381 bpw Sub-8 GiB figures (FIG. 06 – FIG. 08)
# ---------------------------------------------------------------------------
def _row238(suite, idx):
    return groups_238[suite][idx]


def vcq238_overview():
    sections = [
        (
            "Coding · EvalPlus ↑",
            slate,
            [
                ("EvalPlus", 0, "EvalPlus · pass@3"),
                ("EvalPlus", 1, "HumanEval+ · pass@3"),
                ("EvalPlus", 3, "EvalPlus · avg@3"),
                ("EvalPlus", 4, "HumanEval+ · avg@3"),
            ],
        ),
        (
            "Format & reliability ↑",
            slate,
            [
                ("IFEval", 0, "IFEval · strict prompt"),
                ("IFEval", 2, "IFEval · strict inst."),
                ("EvalPlus", 7, "EvalPlus · done in 951s"),
                ("IFEval", 4, "IFEval · valid / 541"),
            ],
        ),
        (
            "Language modeling ↓",
            slate,
            [
                ("Language modeling", 0, "WikiText-2 · perplexity"),
                ("Language modeling", 1, "WikiText-2 · KL"),
                ("Language modeling", 2, "C4 · KL"),
                ("Language modeling", 4, "C4 · Maximum KL"),
            ],
        ),
        (
            "BF16 fidelity · val_128 ↓",
            slate,
            [
                ("BF16 fidelity", 0, "Overall mean KL"),
                ("BF16 fidelity", 1, "FineWeb-Edu"),
                ("BF16 fidelity", 2, "College / grad STEM"),
                ("BF16 fidelity", 3, "Harmony math"),
            ],
        ),
        (
            "Harmony & tails ↓",
            slate,
            [
                ("BF16 fidelity", 4, "Harmony code"),
                ("BF16 fidelity", 5, "Science / chat / JSON"),
                ("BF16 fidelity", 6, "val_128 · 99th pct KL"),
                ("BF16 fidelity", 7, "val_128 · Maximum KL"),
            ],
        ),
        (
            "Long-CoT 2048 ↓",
            slate,
            [
                ("Long sequences", 0, "Overall mean KL"),
                ("Long sequences", 1, "Harmony math"),
                ("Long sequences", 2, "Harmony code"),
                ("Long sequences", 4, "val_long · Maximum KL"),
            ],
        ),
    ]
    a = head(
        1428,
        "FIG. 06    /    SUB-8 GIB PURE 2-BIT  ·  2.381 BPW",
        "NAGI-VCQ at a glance",
        "Paired sub-8 GiB showdown vs AtomicChat GSQ-RCO (7.40 GiB)   ·   ↑ higher   ·   ↓ lower",
    ) + legend(
        labels=[
            (28, "NAGI-VCQ 2.38 (7.72 GiB)", blue),
            (314, "AtomicChat GSQ-RCO-7950M (7.40 GiB)", slate),
        ]
    )
    alt_parts = ["NAGI-VCQ 2.38 bpw (7.72 GiB) vs AtomicChat GSQ-RCO-7950M (7.40 GiB)."]
    for i, (name, base_color, items) in enumerate(sections):
        x = 28 + 385 * (i % 2)
        y = 199 + (i // 2) * 329
        a += r(x, y, 358, 1.5, fg) + ser(x, y + 34, name, 25)
        for j, (suite, idx, k) in enumerate(items):
            _, u, v, d, unit, _ = _row238(suite, idx)
            alt_parts.append(f"{k} {u} vs {v}.")
            Y = y + 63 + 68 * j
            higher = unit == "pp"
            dstr = (fmt(d, False) + " pp") if higher else fmt1(d, True)
            a += t(x, Y, k, 17, fg, 600) + t(
                x + 357, Y, dstr, 16, mut, 500, "end"
            )
            for m, (z, c) in enumerate([(u, blue), (v, base_color)]):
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
    a += r(0, 1193, 800, 153, fg) + label(28, 1223, "FOOTPRINT & VCQ GUARD TELEMETRY  ·  2.381 BPW", bg)
    for x, k, v, d in [
        (28, "File size", "7.7195 GiB", "+323 MiB vs Atomic"),
        (228, "HumanEval+ pass@3", "7–0 win", "+4.29 pp (p = 0.0156)"),
        (430, "VCQ 52-L wins", "44/52 · 13/23", "35/52 Attn · 8/23 FFN"),
        (626, "Reliability", "2.67× safer", "IFEval 18 vs 48 errs"),
    ]:
        a += (
            t(x, 1259, k, 16.2, bg)
            + ser(x, 1296, v, 25, bg)
            + t(x, 1325, d, 13.0, "#ccd8f2")
        )
    a += t(
        28,
        1378,
        "All 6 panels compare NAGI-VCQ (7.72 GiB) directly vs AtomicChat GSQ-RCO-7950M (7.40 GiB) on stock llama.cpp.",
        14.6,
        fg,
        400,
    ) + t(
        28,
        1405,
        "Full 3-way comparisons with 10.00 GiB Unsloth UD-IQ2_XXS (+2.28 GiB) follow in FIG. 07 and FIG. 08.",
        14.6,
        fg,
        400,
    )
    save("vcq238_paired", 1428, a)
    return " ".join(alt_parts)


alt_vcq238_paired = vcq238_overview()


def vcq238_bench():
    rows = [
        ("EvalPlus · Overall+ pass@3 (404 paired)", _row238("EvalPlus", 0)),
        ("EvalPlus · HumanEval+ pass@3 (163 · 7–0, p = 0.016)", _row238("EvalPlus", 1)),
        ("EvalPlus · HumanEval Base pass@3 (163)", _row238("EvalPlus", 2)),
        ("EvalPlus · Overall+ avg@3 (404 paired)", _row238("EvalPlus", 3)),
        ("EvalPlus · HumanEval+ avg@3 (163)", _row238("EvalPlus", 4)),
        ("EvalPlus · MBPP+ avg@3 (241)", _row238("EvalPlus", 5)),
        ("IFEval · Prompt strict (487 paired)", _row238("IFEval", 0)),
        ("IFEval · Prompt loose (487)", _row238("IFEval", 1)),
        ("IFEval · Instruction strict (487)", _row238("IFEval", 2)),
        ("IFEval · Valid completions (541 total)", _row238("IFEval", 4)),
    ]
    step = 104
    h = 250 + len(rows) * step
    a = head(
        h,
        "FIG. 07    /    3-WAY ACCURACY  ·  2.381 BPW",
        "External benchmarks: 7.72 vs 7.40 vs 10.00 GiB",
        "EvalPlus (80× tests) & Google IFEval   ·   #1 of all three on HumanEval+ & EvalPlus+ pass@3",
    ) + legend(
        labels=[
            (28, "NAGI-VCQ (7.72 GiB)", blue),
            (254, "AtomicChat (7.40)", slate),
            (456, "Unsloth (10.00 ref)", ochre),
        ]
    )
    a += t(773, 170, "Higher is better", 16.5, mut, 500, "end")
    for j, (k, row) in enumerate(rows):
        _, x, y, d, _, ref10 = row
        Y = 212 + j * step
        a += t(28, Y, k, 19, fg, 600) + t(
            772, Y, fmt(d, False) + " pp vs Atomic", 16.5, mut, 500, "end"
        )
        for m, z in enumerate([x, y, ref10]):
            c = [blue, slate, ochre][m]
            w = 613 * val(z) / 100
            a += (
                r(28, Y + 12 + m * 21, 613, 13, "#e7e6e0")
                + r(28, Y + 12 + m * 21, w, 13, c)
                + t(
                    772,
                    Y + 24 + m * 21,
                    z,
                    18,
                    blue if m == 0 else fg,
                    600 if not m else 400,
                    "end",
                )
            )
    a += t(
        28,
        h - 42,
        "Scale 0–100%. Blue & slate show paired NAGI vs AtomicChat (404 EP / 487 IFEval); ochre is Unsloth 10 GiB (488 / 522).",
        13.2,
        mut,
        400,
    ) + t(
        28,
        h - 19,
        "On 488-pair NAGI vs Unsloth 10G: EvalPlus pass@3 87.50% vs 87.09% (+0.41 pp), avg@3 83.13% vs 84.49% (p=0.171), 0 loops.",
        13.0,
        mut,
        400,
    )
    save("vcq238_bench", h, a)


vcq238_bench()


def vcq238_fidelity():
    rows = [
        ("WikiText-2 · Perplexity (BF16 = 6.7090)", _row238("Language modeling", 0)),
        ("WikiText-2 · Mean KL (64 chunks)", _row238("Language modeling", 1)),
        ("WikiText-2 · Maximum KL", _row238("Language modeling", 3)),
        ("C4 · Mean KL (64 chunks)", _row238("Language modeling", 2)),
        ("C4 · Maximum KL", _row238("Language modeling", 4)),
        ("val_128 · Overall mean KL (1.57× lower vs Atomic)", _row238("BF16 fidelity", 0)),
        ("val_128 · FineWeb-Edu (1.37× lower)", _row238("BF16 fidelity", 1)),
        ("val_128 · College / grad STEM (1.31× lower)", _row238("BF16 fidelity", 2)),
        ("val_128 · Harmony math (1.92× lower · 63% to 10G)", _row238("BF16 fidelity", 3)),
        ("val_128 · Harmony code (1.89× lower · 63% to 10G)", _row238("BF16 fidelity", 4)),
        ("val_128 · Sci / chat / JSON (2.02× lower · 67% to 10G)", _row238("BF16 fidelity", 5)),
        ("val_128 · 99th percentile KL", _row238("BF16 fidelity", 6)),
        ("val_long_2048 · Harmony math (1.58× lower)", _row238("Long sequences", 1)),
    ]
    step = 104
    h = 250 + len(rows) * step
    a = head(
        h,
        "FIG. 08    /    3-WAY FIDELITY  ·  2.381 BPW",
        "BF16 fidelity: 7.72 vs 7.40 vs 10.00 GiB",
        "Closes 48%–67% of the Harmony KL gap to 10 GiB Unsloth using only 12% of the extra bytes",
    ) + legend(
        labels=[
            (28, "NAGI-VCQ (7.72 GiB)", blue),
            (254, "AtomicChat (7.40)", slate),
            (456, "Unsloth (10.00 ref)", ochre),
        ]
    )
    a += t(773, 170, "Lower is better", 16.5, mut, 500, "end")
    for j, (k, row) in enumerate(rows):
        _, x, y, d, _, ref10 = row
        Y = 212 + j * step
        dc = red if d > 0 else mut
        a += t(28, Y, k, 19, fg, 600) + t(
            772, Y, fmt1(d, True) + " vs Atomic", 16.5, dc, 600 if d > 0 else 500, "end"
        )
        mx = max(val(x), val(y), val(ref10))
        for m, z in enumerate([x, y, ref10]):
            c = [blue, slate, ochre][m]
            w = 613 * val(z) / mx
            a += (
                r(28, Y + 12 + m * 21, 613, 13, "#e7e6e0")
                + r(28, Y + 12 + m * 21, w, 13, c)
                + t(
                    772,
                    Y + 24 + m * 21,
                    z,
                    18,
                    blue if m == 0 else fg,
                    600 if not m else 400,
                    "end",
                )
            )
    a += t(
        28,
        h - 42,
        "Top-1 BF16 match: WT2 78.05% vs 77.15% Atomic (88.43% Unsloth 10G) · C4 75.62% vs 73.54% (86.81%).",
        13.6,
        mut,
        400,
    ) + t(
        28,
        h - 19,
        "β_top10: 0.906–0.958 vs 0.810–0.912 (AtomicChat) & 0.953–0.983 (Unsloth 10G); Stock IQ2_XXS: 9.91 PPL.",
        13.6,
        mut,
        400,
    )
    save("vcq238_fidelity", h, a)


vcq238_fidelity()


# ---------------------------------------------------------------------------
# NAGI v2 (3.095 bpw) figures preserved intact (FIG. 09 – FIG. 21)
# ---------------------------------------------------------------------------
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
            "FIG. 09    /    2-BIT 3.095 BPW  ·  E22-S2",
            "NAGI v2 at a glance",
            "Paired scores vs Unsloth UD-IQ2_XXS   ·   ↑ higher is better   ·   ↓ lower is better",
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
    a += r(0, 1193, 800, 153, fg) + label(28, 1223, "FOOTPRINT & GENERATION  ·  3.095 BPW", bg)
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
        "Differences compare NAGI v2 with Unsloth UD-IQ2_XXS. Gold token and loop counts use n = 5.",
        17,
        fg,
        400,
    )
    save("paired", 1428, a)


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
            "Zero-based scale per pair. Relative change vs Unsloth UD-IQ2_XXS."
            if rel
            else "Scale 0–100%. Differences in percentage points for NAGI v2 vs Unsloth UD-IQ2_XXS."
        ),
        16,
        mut,
        400,
    )
    save(f"fig{i}", h, a)


def ood():
    a = (
        r(0, 0, 800, 430, fg)
        + label(30, 44, "FIG. 16    /    HELD-OUT TESTS  ·  3.095 BPW", "#abcbff")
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
for n, i in enumerate(order, 10):
    if i != 5:
        plot(i, n)

a = head(
    368,
    "FIG. 21    /    DISTILLATION  ·  3.095 BPW",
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
    alt_str = (
        title0
        + ". NAGI v2 vs Unsloth. "
        + "; ".join(
            f"{k} {x} vs {y}" + (" and E20 " + e[0] if e else "")
            for k, x, y, d, *e in rows
        )
    )
    return f"![{alt_str}](assets/fig{i}.png)"


md = (
    (root / "card.md.in")
    .read_text(encoding="utf-8")
    .replace("{{omega45_paired}}", "![" + alt_omega45_paired + "](assets/omega45_paired.png)")
    .replace("{{vcq238_paired}}", "![" + alt_vcq238_paired + "](assets/vcq238_paired.png)")
    .replace("{{paired}}", "![" + alt + "](assets/paired.png)")
)
for i in order:
    md = md.replace("{{fig" + str(i) + "}}", img(i))
files = re.findall(r"\]\((assets/[^)]+\.png)\)", md)
expected_assets = 23
unresolved_macros = re.findall(r"\{\{[a-zA-Z0-9_]+\}\}", md)
if len(set(files)) != expected_assets or unresolved_macros:
    raise ValueError(
        f"Check image references in card.md.in (got {len(set(files))}, expected {expected_assets}, unresolved={unresolved_macros})"
    )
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
<title>NAGI v3 Omega, v2 & NAGI-VCQ • model card</title><style>
body{margin:20px auto;max-width:850px;padding:0 18px 64px;color:#23324a;font:17px/1.6 system-ui;overflow-wrap:anywhere}
img{max-width:100%;vertical-align:middle}pre{overflow:auto;background:#f5f5f5;padding:12px}a{color:#1647aa}
details{border:1px solid #d9d6cc;background:#faf8f1;padding:10px 14px;margin:14px 0}
summary{cursor:pointer;font-weight:600;color:#101f39}
</style><main>"""
    + body
    + "</main></html>"
)
(o / "index.html").write_text(page, encoding="utf-8")
p.route("https://**", lambda route: route.abort())
p.goto((o / "index.html").as_uri())
for width in (390, 940):
    p.set_viewport_size({"width": width, "height": 900})
    if not p.evaluate("() => document.documentElement.scrollWidth <= innerWidth"):
        raise RuntimeError(f"Collapsed preview overflow at {width}px")
    ok = p.evaluate(f"""async () => {{
      document.querySelectorAll('details').forEach(d => d.open = true);
      const imgs = [...document.querySelectorAll('img[src^="assets/"]')];
      await Promise.all(imgs.map(i => i.complete ? Promise.resolve() : new Promise(res => {{ i.onload = res; i.onerror = res; }})));
      return document.documentElement.scrollWidth <= innerWidth && imgs.filter(i => i.naturalWidth === 1600).length === {expected_assets};
    }}""")
    p.evaluate("() => document.querySelectorAll('details').forEach(d => d.open = false)")
    if not ok:
        raise RuntimeError(f"Expanded preview failed at {width}px")
print(b.version, o / "index.html", f"({expected_assets} assets @ 1600px verified; collapsed + expanded)")
b.close()
pw.stop()
