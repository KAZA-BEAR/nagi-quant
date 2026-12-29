# Muse-Glimmer 1.5 30B · Hugging Face model card

Rebuild the [published card](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/tree/47f5a94b759311b6510ac8169ad8fcc5226d7561) from its text, benchmark snapshot and figure code. No model download, GPU, Hub token or publication step is involved.

## Build from the repository root

```sh
cd docs/model-card
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
.venv/bin/python build.py
```

Open `build/index.html` for a local preview. External badges require internet access. The build checks all 22 local images (`1600px` wide) and page width at 390 and 940 px. Inspect the badges, text fit and chart labels visually too. Hugging Face uses its own CSS.

- `build/card.zip` contains only the Hub README and the 22 referenced PNGs (NAGI v3 Omega 4.49 bpw + NAGI-VCQ 2.38 bpw + NAGI v2 3.095 bpw). Keep the relative `assets/` paths when publishing. Leave unrelated Hub files untouched.
- `build/svg/` contains the editable vector figures.
- `reference.sha256` records the original README, SVG sources and rendered PNGs. Run the following from this directory to check a fresh build.

```sh
(cd build && shasum -a 256 -c ../reference.sha256)
```

The reference used macOS, Chrome 159.0.8154.113, Helvetica Neue, Arial and Baskerville. The renderer prefers installed Chrome on macOS or Linux and otherwise uses Playwright Chromium. Browser, OS and font differences can change PNG hashes. Compare the README and SVG hashes first, then review the rendered differences. Refresh the reference only after reviewing an intentional revision.

## Adapt for another release

1. Check the [experiment index](../../experiments/INDEX.md) and original receipts. `metrics.csv` is a **55-row display snapshot**, with published rounding. Preserve the metric order within each suite. Differences are NAGI minus Unsloth in percentage points for accuracy, relative percent for fidelity and perplexity. Use the original precision for differences. E20 appears only on Gold three-attempt rows.
2. Edit `card.md.in` for metadata, badges, download links, model details, interpretation, limitations and citations. The builder expands `{{paired}}` and `{{fig1}}` through `{{fig11}}` into figures with score-based alt text.
3. Update `build.py` alongside the CSV. The suite order, expected lengths, subtitles and 24 overview selections are positional. Review the literal banner values in `cover()`, footprint and generation figures in `overview()`, exact held-out counts in `ood()`, and the distillation panel after the plotting loop. Check their prose and alt text against the same receipts. Changing the CSV alone cannot update these fields.
4. Keep the banner first and overview second. Show both absolute scores and their difference. Accuracy bars span 0–100%. Perplexity and KL bars start at zero with a shared scale within each pair. Keep uncertainty, regressions and worst cases visible.
5. Build and inspect locally before publishing. Commit the sources and reviewed reference hashes. Generated assets stay under the ignored `build/` directory.
