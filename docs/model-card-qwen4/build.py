"""Build the Qwen4-35B-A3B Nagi-E27 HF model card locally (identical design system to Glimmer docs/model-card)."""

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

groups: dict[str, list[tuple]] = {}
with (root / "metrics_qwen4.csv").open(encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for suite, metric, nagi, unsloth, diff, unit in reader:
        groups.setdefault(suite, []).append((metric, nagi, unsloth, float(diff), unit))

pw = sync_playwright().start()
b = pw.chromium.launch(
    channel="chrome"
    if shutil.which("google-chrome") or Path("/Applications/Google Chrome.app").exists()
    else "chromium"
)
p = b.new_page(device_scale_factor=1)

fg = "#101f39"
blue = "#1647aa"
red = "#b03c22"
mut = "#4d5a6c"
line = "#c8cbd0"
bg = "#faf8f1"
slate = "#69758a"
ochre = "#94611e"


def t(x, y, v, size=18, c="#091621", w=500, align="start", space=0, font="Helvetica Neue"):
    return (
        f'<text x="{x}" y="{y}" font-family="{font},Arial" font-size="{size}" '
        f'font-weight="{w}" fill="{c}" letter-spacing="{space}" text-anchor="{align}">'
        f"{html.escape(str(v))}</text>"
    )


def r(x, y, w, h, c, rad=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{rad}"/>'


def ser(x, y, v, size, c=fg, align="start", w=400):
    return t(x, y, v, size, c, w, align, -0.035 * size, "Baskerville")


def label(x, y, v, c=fg, align="start"):
    return t(x, y, v, 14, c, 600, align, 1.65)


def val(x):
    return float(str(x).rstrip("%").replace(",", ""))


def fmt1(d, rel):
    if not d:
        return "0.0%" if rel else "0.00"
    if rel:
        return f"{d:+.1f}%".replace("-", "−")
    return f"{d:+.2f}".replace("-", "−")


def save(name, h, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="1600" height="{2 * h}">'
        + body
        + "</svg>"
    )
    (o / "svg" / f"{name}.svg").write_text(svg, encoding="utf-8")
    p.set_viewport_size({"width": 1600, "height": h * 2})
    p.set_content("<style>body{margin:0}</style>" + svg)
    p.screenshot(path=str(o / f"assets/{name}.png"), omit_background=True)


def head(h, no, name, sub):
    return (
        r(0, 0, 800, h, bg)
        + r(26, 20, 748, 2, fg)
        + label(27, 52, no, blue)
        + ser(26, 100, name, 42)
        + t(26, 135, sub, 16.5, mut, 400)
    )


def legend(labels):
    a = ""
    for x, k, c in labels:
        a += r(x, 157, 17, 13, c) + t(x + 25, 170, k, 18, fg, 500)
    return a


def cover():
    a = (
        r(0, 0, 800, 480, bg)
        + r(28, 22, 744, 3, fg)
        + label(28, 53, "QWEN4   35B-A3B    /    256-EXPERT  MOE")
        + label(772, 53, "2.06  ·  3.56  ·  4.53 BPW", fg, "end")
        + r(28, 68, 744, 1, fg)
    )
    a += ser(20, 205, "NAGI", 146) + ser(377, 153, "E27", 48, blue)
    a += t(31, 251, "11.55 · 15.05 · 19.11 GiB  (+ 10.73G PLE)", 16.5, fg, 500) + t(
        31, 283, "Three stock-GGUF MoE tiers for llama.cpp", 16.5, mut, 400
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
        (30, "−4.43%", "WT2 PPL (IQ2_XXS)"),
        (218, "+6.43 pp", "IFEval (p = .029)"),
        (415, "−26.2%", "IFEval Tokens"),
        (606, "7.5509", "15.05G < 19.1G"),
    ]:
        a += ser(x, 385, n, 44, blue) + t(x, 417, k, 17.5, fg)
    a += t(
        30,
        457,
        "Zero custom kernels · 0 OPKL · Lean 4 Pillar XXIV (315 theorems) · Boundary Law #35 bitrate-adaptive shrinkage",
        14.8,
        mut,
        400,
    )
    save("cover", 480, a)


def lineup():
    h = 1016
    a = head(
        h,
        "OVERVIEW    /    THREE STOCK-GGUF MOE TIERS",
        "Choose your build",
        "Unmodified llama.cpp · Shared 10.73 GiB Q4 PLE Shard-2 · mmproj-BF16 compatible",
    )
    cards = [
        {
            "accent": blue,
            "kicker": "TIER 1 · 2-BIT FLAGSHIP",
            "name": "Nagi-E27-IQ2_XXS",
            "size": "11.55 GiB",
            "bpw": "2.06 bpw core",
            "hw1": "12 GB VRAM (+ RAM PLE)",
            "hw2": "24 GB unified memory Mac",
            "rows": [
                ("WT2 PPL (vs 8.2221)", "7.8577", blue),
                ("IFEval loose (p=.029)", "87.15%", blue),
                ("EvalPlus+ pass@2", "87.28%", blue),
                ("40L layers accepted", "39 / 40", fg),
            ],
            "vs": "vs Unsloth UD-IQ2_XXS (+0 B)",
            "win": "−4.43% PPL · +6.43 pp IFEval",
            "tag": "0 IFEval loops · −26% tokens",
        },
        {
            "accent": fg,
            "kicker": "TIER 2 · DAILY DRIVER",
            "name": "Nagi-E27-Q2_K_XL",
            "size": "15.05 GiB",
            "bpw": "3.56 bpw core",
            "hw1": "16 GB VRAM (+ RAM PLE)",
            "hw2": "24–32 GB unified memory",
            "rows": [
                ("WT2 PPL (vs 7.6569)", "7.5509", blue),
                ("vs Unsloth 19.1G IQ4", "−0.1425", blue),
                ("shexp → Q8_0", "120 / 120", fg),
                ("40L guard loss", "−12.62%", fg),
            ],
            "vs": "vs Unsloth UD-Q2_K_XL (−1 MiB)",
            "win": "Best PPL · beats 19.1G IQ4_XS",
            "tag": "Saves 4.06 GiB VRAM vs IQ4",
        },
        {
            "accent": ochre,
            "kicker": "TIER 3 · 4-BIT ARCHIVAL",
            "name": "Nagi-E27-IQ4_XS",
            "size": "19.11 GiB",
            "bpw": "4.53 bpw core",
            "hw1": "24 GB VRAM (+ RAM PLE)",
            "hw2": "32+ GB unified memory",
            "rows": [
                ("WT2 PPL (vs 7.6934)", "7.7014", ochre),
                ("PPL delta (tie)", "+0.10%", mut),
                ("hc_up → Q8_0", "80 / 80", fg),
                ("40L layers accepted", "40 / 40", blue),
            ],
            "vs": "vs Unsloth UD-IQ4_XS (−1.25 MiB)",
            "win": "100% layers · −13.35% guard",
            "tag": "Recommend 15.05G for PPL",
        },
    ]
    for idx, c in enumerate(cards):
        x = 26 + idx * 256
        w = 236
        a += (
            f'<rect x="{x}" y="160" width="{w}" height="398" fill="#f3f0e6" stroke="#dad7cc" stroke-width="1"/>'
            + r(x, 160, w, 4, c["accent"])
            + t(x + 14, 187, c["kicker"], 11.2, c["accent"], 700, "start", 1.0)
            + ser(x + 14, 220, c["name"], 21.5, fg)
            + ser(x + 14, 260, c["size"], 31, c["accent"])
            + t(x + w - 14, 258, c["bpw"], 12.5, mut, 500, "end")
            + r(x + 14, 274, w - 28, 1, "#d5d2c8")
            + t(x + 14, 297, c["hw1"], 13.5, fg, 600)
            + t(x + 14, 316, c["hw2"], 12.5, mut, 400)
            + r(x + 14, 330, w - 28, 1, "#d5d2c8")
        )
        for j, (lbl, v_str, vc) in enumerate(c["rows"]):
            ry = 355 + j * 31
            a += t(x + 14, ry, lbl, 12.2, mut, 400) + t(x + w - 14, ry, v_str, 13.8, vc, 600, "end")
        a += (
            r(x + 14, 474, w - 28, 1, "#d5d2c8")
            + t(x + 14, 497, c["vs"], 12.0, fg, 600)
            + t(x + 14, 517, c["win"], 12.0, mut, 400)
            + t(x + 14, 540, c["tag"], 12.2, c["accent"], 600)
        )

    a += r(26, 582, 748, 1.5, fg) + ser(26, 617, "Size-to-quality ladder across all three tiers", 26, fg)
    for lx, lk, lc in [
        (26, "IQ2_XXS (11.55 GiB)", blue),
        (225, "Q2_K_XL (15.05 GiB)", fg),
        (425, "IQ4_XS (19.11 GiB)", ochre),
    ]:
        a += r(lx, 634, 15, 11, lc) + t(lx + 21, 645, lk, 14, fg, 500)
    a += t(774, 645, "All share 10.73 GiB Q4 PLE", 13.5, mut, 400, "end")

    ladder_panels = [
        (
            26, 678, "Shard-1 GPU Core size (GiB ↓)", 22.0,
            [("11.55 GiB", 11.5453, blue), ("15.05 GiB", 15.0506, fg), ("19.11 GiB", 19.1061, ochre)],
        ),
        (
            418, 678, "Full WikiText-2 PPL ↓ (lower is better)", 9.0,
            [("7.8577", 7.8577, blue), ("7.5509", 7.5509, fg), ("7.7014", 7.7014, ochre)],
        ),
        (
            26, 786, "40L Deployed Guard Loss Reduction vs Unsloth ↑", 35.0,
            [("−29.10%", 29.10, blue), ("−12.62%", 12.62, fg), ("−13.35%", 13.35, ochre)],
        ),
        (
            418, 786, "40L Layers Passing 5-Domain Guard ↑", 100.0,
            [("97.5% (39/40)", 97.5, blue), ("72.5% (29/40)", 72.5, fg), ("100% (40/40)", 100.0, ochre)],
        ),
    ]
    bar_w = 248
    for px, py, ptitle, vmax, bars in ladder_panels:
        a += t(px, py, ptitle, 15.0, fg, 600)
        for j, (v_lbl, v_num, bc) in enumerate(bars):
            by = py + 14 + j * 21
            bw = bar_w * min(v_num, vmax) / vmax
            a += (
                r(px, by, bar_w, 11, "#e6e5e0")
                + r(px, by, bw, 11, bc)
                + t(px + 356, by + 11, v_lbl, 14.5, bc if j != 1 else fg, 600, "end")
            )

    a += r(0, 892, 800, 82, fg)
    for x, k, v in [
        (28, "Architecture", "911 tensors · 35B-A3B"),
        (232, "Distillation", "0 OPKL · 0 kernels"),
        (424, "Shrinkage law", "Boundary Law #35"),
        (606, "Formal proofs", "24 Lean 4 · 315 thm"),
    ]:
        a += t(x, 922, k, 13, "#abcbff", 600) + t(x, 951, v, 17, bg, 600)

    a += t(
        26, 1002,
        "Full WikiText-2 PPL measured on stock llama-perplexity (-c 512 -ngl 99 -fa on -b 512) with identical 10.73 GiB Q4 PLE.",
        12.8, mut, 400,
    )
    save("lineup", h, a)


def _row(suite, idx):
    return groups[suite][idx]


def iq2xxs_paired():
    sections = [
        (
            "Google IFEval (n=249) ↑",
            [
                ("IFEval", 0, "Prompt strict"),
                ("IFEval", 1, "Prompt loose · p=.029"),
                ("IFEval", 2, "Instruction strict"),
                ("IFEval", 3, "Instruction loose"),
            ],
        ),
        (
            "EvalPlus (n=519) ↑",
            [
                ("EvalPlus", 0, "Overall+ · pass@2"),
                ("EvalPlus", 1, "Overall+ · avg@2"),
                ("EvalPlus", 2, "MBPP+ · pass@2"),
                ("EvalPlus", 4, "Overall Base · pass@2"),
            ],
        ),
        (
            "Language & Efficiency ↓",
            [
                ("Language modeling", 0, "WikiText-2 PPL"),
                ("Efficiency", 0, "IFEval tok / reply"),
                ("Efficiency", 1, "EvalPlus tok / reply"),
                ("Efficiency", 2, "EvalPlus runtime errs"),
            ],
        ),
        (
            "6L Canary BF16 KL ↓",
            [
                ("Canary 6L KL", 0, "Overall 5-domain KL"),
                ("Canary 6L KL", 1, "Code KL"),
                ("Canary 6L KL", 2, "IFEval KL"),
                ("Canary 6L KL", 4, "Agentic OOD KL"),
            ],
        ),
    ]
    h = 1096
    a = head(
        h,
        "FIG. 01    /    EXTREME 2-BIT FLAGSHIP  ·  11.55 GiB (+0 B)",
        "Nagi-E27-IQ2_XXS at a glance",
        "Paired scores vs Unsloth UD-IQ2_XXS   ·   ↑ higher is better   ·   ↓ lower is better",
    ) + legend([(28, "Nagi-E27-IQ2_XXS", blue), (252, "Unsloth UD-IQ2_XXS", slate)])
    alt_parts = ["Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS."]
    for i, (name, items) in enumerate(sections):
        x = 28 + 385 * (i % 2)
        y = 199 + (i // 2) * 340
        a += r(x, y, 358, 1.5, fg) + ser(x, y + 34, name, 26)
        for j, (suite, idx, k) in enumerate(items):
            _, u, v, d, unit = _row(suite, idx)
            alt_parts.append(f"{k} {u} vs {v}.")
            Y = y + 63 + 68 * j
            higher = unit == "pp"
            rel = unit == "%"
            win = (d > 0) if higher else (d < 0)
            bad = (d < 0) if higher else (d > 0)
            dc = blue if win else (red if bad else mut)
            a += t(x, Y, k, 16, fg, 600) + t(
                x + 358, Y, (f"{d:+.2f} pp".replace("-", "−") if higher else fmt1(d, rel)), 15, dc, 600, "end"
            )
            mx = 100.0 if higher else max(val(u), val(v))
            for m, z in enumerate([u, v]):
                bw = 250 * val(z) / mx
                a += (
                    r(x, Y + 11 + m * 18, 250, 11, "#e7e6e0")
                    + r(x, Y + 11 + m * 18, bw, 11, blue if m == 0 else slate)
                    + t(x + 358, Y + 21 + m * 18, z, 15, blue if m == 0 else fg, 600 if m == 0 else 400, "end")
                )
    a += r(0, 896, 800, 156, fg)
    for x, k, v, sub in [
        (28, "Footprint", "11.55 GiB", "+0 B vs Unsloth"),
        (222, "WT2 PPL", "7.8577", "−0.3644 (−4.43%)"),
        (420, "IFEval Loose", "87.15%", "+6.43 pp (p=.029)"),
        (615, "Throughput", "+38.3%", "350 vs 253 (0 loops)"),
    ]:
        a += t(x, 932, k, 13, "#abcbff", 600) + ser(x, 982, v, 36, bg) + t(x, 1016, sub, 14, "#ccd8f2")
    a += t(
        26, h - 18,
        "Accuracy bars span 0–100%; perplexity, tokens, errors and KL use zero-based per-pair scale.",
        13.5, mut, 400,
    )
    save("iq2xxs_paired", h, a)
    return " ".join(alt_parts)


def bar_panel(fname, fig_no, title, sub, rows, footer1, footer2, higher=True, labels=None):
    step = 84
    h = 254 + len(rows) * step
    if labels is None:
        labels = [(28, "Nagi-E27-IQ2_XXS", blue), (252, "Unsloth UD-IQ2_XXS", slate)]
    a = head(h, fig_no, title, sub) + legend(labels)
    a += t(773, 170, "Higher is better" if higher else "Lower is better", 17, mut, 500, "end")
    for j, (k, x, y, d, unit) in enumerate(rows):
        Y = 212 + j * step
        rel = unit == "%"
        win = (d > 0) if higher else (d < 0)
        bad = (d < 0) if higher else (d > 0)
        dc = blue if win else (red if bad else mut)
        dtxt = (f"{d:+.2f} pp".replace("-", "−") if unit == "pp" else fmt1(d, rel))
        a += t(28, Y, k, 19.5, fg, 600) + t(772, Y, dtxt, 18, dc, 600, "end")
        mx = 100.0 if unit == "pp" else max(val(x), val(y))
        for m, z in enumerate([x, y]):
            w = 613 * val(z) / mx
            a += (
                r(28, Y + 12 + m * 22, 613, 14, "#e7e6e0")
                + r(28, Y + 12 + m * 22, w, 14, blue if m == 0 else slate)
                + t(772, Y + 25 + m * 22, z, 19, blue if m == 0 else fg, 600 if not m else 400, "end")
            )
    a += t(28, h - 42, footer1, 13.5, mut, 400) + t(28, h - 19, footer2, 13.5, mut, 400)
    save(fname, h, a)


def law35_ablation():
    a = head(
        408,
        "FIG. 06    /    BOUNDARY LAW #35  ·  SHRINKAGE ABLATION",
        "Bitrate-adaptive OOD correlation shrinkage",
        "Uniform aggressive η_floor = 0.12 (v1)   →   Tier-adaptive η_floor = 0.30 / 0.50 / 0.62 (v2)",
    )
    for j, (name, n1, n2, delta, sub, c) in enumerate(
        [
            ("L20 Semantic Layer", "0 / 3", "3 / 3", "+3 tiers", "Flipped all 3 tiers to PASS", blue),
            ("IQ2_XXS 40L Accept", "50%", "97.5%", "39 / 40", "−29.10% 40L guard loss", blue),
            ("IQ4_XS 40L Accept", "17%", "100%", "40 / 40", "0 OOD agentic regressions", blue),
        ]
    ):
        x = 26 + 255 * j
        a += (
            r(x, 165, 233, 1, mut)
            + t(x, 198, name, 20, fg, 600)
            + ser(x, 265, delta, 44, c)
            + t(x, 309, n1 + "  →  " + n2, 18.5, fg)
            + t(x, 338, sub, 15.5, mut)
        )
    a += t(
        26, 382,
        "At 3–4 bit where base MSE is 5×–20× smaller, aggressive η=0.18 overfits narrow-cal correlations onto OOD agentic.",
        13.5, mut, 400,
    )
    save("law35_ablation", 408, a)


cover()
lineup()
alt_iq2_paired = iq2xxs_paired()
bar_panel(
    "iq2xxs_ifeval",
    "FIG. 02    /    GOOGLE IFEVAL  ·  11.55 GiB",
    "Instruction following (IFEval)",
    "249 paired prompts in 706s dual-packed H200 · temp=0.0, low reasoning",
    groups["IFEval"],
    "Scale 0–100%. Loose: 32–16 (+6.43 pp, 95% CI [+1.20, +12.05], p=.029). Strict: 31–17 (+5.62 pp, CI [+0.40, +11.24]).",
    "Throughput: Nagi 350/541 (0 loops, 641.6 tok) vs Unsloth 253/541 (1 loop, 869.5 tok; −26.2% tokens).",
    higher=True,
)
bar_panel(
    "iq2xxs_evalplus",
    "FIG. 03    /    EVALPLUS  ·  11.55 GiB",
    "Code generation (EvalPlus)",
    "519 paired tasks (1,008 samples, n=2) in 1,316s H200 · temp=0.6, top_p=0.95",
    groups["EvalPlus"],
    "Scale 0–100%. Overall+: 16–14 (+0.39 pp, p=.856); MBPP+: 11–9 (+0.56 pp); Base: 6–10 (−0.77 pp, p=.454).",
    "Efficiency: Nagi 290.1 vs Unsloth 375.5 tok/reply (−22.7%), 39 vs 59 errors (−33.9%), 99.90% vs 99.80% zero-loop.",
    higher=True,
)
bar_panel(
    "iq2xxs_canary_kl",
    "FIG. 04    /    BF16 FIDELITY  ·  6-LAYER CANARY (ZERO KKT)",
    "5-domain BF16 KL divergence",
    "80 × 1,024 holdout tokens (5 zero-leak domains, OOD agentic) · 5/40 layers",
    groups["Canary 6L KL"],
    "Zero-based scale per pair. Only 5 of 40 layers modified (12.5% of model, zero KKT reallocation yet).",
    "All 5 domains + p99 (−11.33%) + p99.9 (−0.96%) improved simultaneously under Boundary Law #35 (η_floor = 0.30).",
    higher=False,
)
bar_panel(
    "ppl_ladder_all3",
    "FIG. 05    /    LANGUAGE MODELING  ·  ALL THREE TIERS",
    "Full WikiText-2 perplexity across all tiers",
    "Stock /app/llama-perplexity (-c 512 -ngl 99 -fa on -b 512) · Shared 10.73G Q4 PLE",
    groups["Language modeling"],
    "Zero-based scale. Q2_K_XL (15.05G, 7.5509) beats Unsloth 19.11G IQ4_XS (7.6934) by −0.1425 PPL (−4.06G VRAM).",
    "IQ2_XXS (11.55G, 7.8577) closes 64.5% of the gap to 15.05G Unsloth (−3.50G VRAM). IQ4_XS ties (0.1σ).",
    higher=False,
    labels=[(28, "Nagi-E27 (Ours)", blue), (252, "Unsloth (Same Size)", slate)],
)
law35_ablation()

alt_map = {
    "{{iq2xxs_paired}}": f"![{alt_iq2_paired}](assets/iq2xxs_paired.png)",
    "{{iq2xxs_ifeval}}": "![Google IFEval 249 paired prompts: Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS. Prompt strict 81.93% vs 76.31% (+5.62 pp), Prompt loose 87.15% vs 80.72% (+6.43 pp, p=.029), Inst strict 90.03% vs 88.02%, Inst loose 92.77% vs 90.29%](assets/iq2xxs_ifeval.png)",
    "{{iq2xxs_evalplus}}": "![EvalPlus 519 paired problems: Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS. Overall+ pass@2 87.28% vs 86.90%, MBPP+ 85.15% vs 84.59%, HumanEval+ 91.98% vs 91.98%, Base 97.11% vs 97.88%, −22.7% fewer tokens](assets/iq2xxs_evalplus.png)",
    "{{iq2xxs_canary_kl}}": "![6-layer 5-domain BF16 KL canary: Nagi-E27-IQ2_XXS cuts overall KL −6.85%, Code −20.89%, IFEval −8.47%, FineWeb −5.01%, OOD Agentic −4.34%, Math −3.68%, p99 −11.33%](assets/iq2xxs_canary_kl.png)",
    "{{ppl_ladder_all3}}": "![Full WikiText-2 PPL across all 3 tiers: IQ2_XXS 7.8577 vs 8.2221 (−4.43%), Q2_K_XL 7.5509 vs 7.6569 (−1.38%, beating 19.11G Unsloth IQ4_XS 7.6934), IQ4_XS 7.7014 vs 7.6934 tie](assets/ppl_ladder_all3.png)",
    "{{law35_ablation}}": "![Boundary Law #35 ablation: Tier-adaptive shrinkage η_floor=0.30/0.50/0.62 flips L20 from 0/3 to 3/3 and raises 40L acceptance to 97.5% IQ2_XXS and 100% IQ4_XS](assets/law35_ablation.png)",
}

md = (root / "card.md.in").read_text(encoding="utf-8")
for k, v in alt_map.items():
    md = md.replace(k, v)
files = re.findall(r"\]\((assets/[^)]+\.png)\)", md)
expected_assets = 8
unresolved = re.findall(r"\{\{[a-zA-Z0-9_]+\}\}", md)
if len(set(files)) != expected_assets or unresolved:
    raise ValueError(f"Asset mismatch: got {len(set(files))}, expected {expected_assets}, unresolved={unresolved}")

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
    lambda m: '<h2 id="' + re.sub("[^a-z0-9 -]", "", m[1].lower()).replace(" ", "-") + '">' + m[1] + "</h2>",
    body,
)
page = (
    """<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>NAGI E27 • Qwen4-35B-A3B model card</title><style>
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
