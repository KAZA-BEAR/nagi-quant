# Qwen4-35B-A3B · Hugging Face model card

Rebuild the Qwen4-35B-A3B Nagi-E27 Hugging Face model card (`nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF`) from its text, benchmark snapshot, and figure code. Mirrors the `docs/model-card/` Glimmer design system identically. No model download, GPU, Hub token, or publication step is involved.

## Build from this directory

```sh
cd docs/model-card-qwen4
../model-card/.venv/bin/python build.py
```

Open `build/index.html` for a local preview. The build validates all 8 local PNG assets (`1600px` wide) and checks collapsed + expanded overflow at `390px` and `940px` viewports.

- `build/card.zip` contains only `README.md` and the 8 referenced `assets/*.png` figures.
- `build/svg/` contains editable vector sources.
- `reference.sha256` records the reviewed `README.md`, SVG sources, and rendered PNGs.
