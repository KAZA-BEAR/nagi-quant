<div align="center">

# Nagi Quant

**Low-bit GGUF models and quantization tools for stock llama.cpp**

Run Muse-Glimmer 30B from a 7.72 GiB file or choose from three Qwen4 MoE builds.

All six builds use standard GGUF formats and run without custom kernels.

[Choose a model](#choose-a-model) · [Quickstart](#quickstart) · [Results](#results) · [Research](#research) · [Verify](#verify)

</div>

## Choose a model

### Muse-Glimmer 1.5 30B

Each build is a single file. Choose **VCQ** for the smallest download or **Omega** for the closest match to the original BF16 model on WikiText-2.

| GGUF file | Size | Bits per weight | WikiText-2 PPL ↓ |
|:---|---:|---:|---:|
| [VCQ](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf) | 7.72 GiB | 2.38 | 8.5054 |
| [v2 IQ2_XXS](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf) | 10.03 GiB | 3.10 | 7.1419 |
| [v3 Omega](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf) | 14.57 GiB | 4.49 | 6.7686 |

[Model card and hardware guide](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [Compare all three builds](docs/figures/nagi_3tier_lineup.png)

### Qwen4 35B-A3B · Mixture of experts

Download **both files** in one tier folder. Each tier includes a 10.73 GiB embedding shard that can stay in CPU RAM. **Q2_K_XL** had the lowest perplexity of the three builds.

| Tier folder | Core | Both files | WikiText-2 PPL ↓ |
|:---|---:|---:|---:|
| [ACT IQ2_XXS](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-IQ2_XXS) | 11.55 GiB | 22.27 GiB | 7.8577 |
| [ACT Q2_K_XL](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-Q2_K_XL) | 15.05 GiB | 25.78 GiB | 7.5509 |
| [ACT IQ4_XS](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-IQ4_XS) | 19.11 GiB | 29.84 GiB | 7.7014 |

[Model card and offload options](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF) · [Qwen3 8B companion](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)

Sizes are rounded after summing the bytes for each build. Allow extra memory for the context window, KV cache and runtime buffers. Lower perplexity (PPL) is better within each model family.

## Quickstart

Install [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Run the following in a shell to start a local chat server with Muse-Glimmer VCQ.

```bash
MODEL=Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf
hf download nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF "$MODEL" --local-dir .

llama-server -m "$MODEL" -c 4096 -ngl 99 -fa on --jinja \
  --temp 0.6 --top-p 0.95 --top-k 40 --reasoning-effort low
```

Open [localhost:8080](http://localhost:8080) when the server is ready. Reduce `-ngl` to move more layers to CPU RAM if GPU memory is tight.

<details>
<summary>Run Qwen4 with the embedding shard in CPU RAM</summary>

Keep both shards in the same folder. Point the server at the first file and llama.cpp will load the second automatically.

```bash
TIER=Nagi-E27-IQ2_XXS
hf download nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF --include "${TIER}/*" --local-dir .

llama-server -m "${TIER}/Qwen4-35B-A3B-${TIER}-00001-of-00002.gguf" \
  -ot "per_layer_token_embd=CPU" -c 4096 -ngl 99 -fa on --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --chat-template-kwargs '{"reasoning_effort": "low"}'
```

For the other tiers, set `TIER` to `Nagi-E27-Q2_K_XL` or `Nagi-E27-IQ4_XS` before downloading.

</details>

## Results

### Muse-Glimmer at 14.6 GiB

Omega scored 6.7686 on WikiText-2, **0.89% above BF16** (6.7090). The paired benchmarks show where that improvement carried over and where it didn't.

| Metric | Nagi Omega | Unsloth UD-Q4_K_XL |
|:---|---:|---:|
| File size | 14.57 GiB | 14.61 GiB |
| WikiText-2 perplexity ↓ | **6.7686** | 6.8984 |
| LiveCodeBench ↑ | **88.56%** | 84.08% |
| IFEval strict prompt ↑ | **91.47%** | 90.72% |
| EvalPlus avg@3 ↑ | **84.47%** | 84.10% |
| EvalPlus pass@3 ↑ | 87.43% | **87.80%** |

LiveCodeBench used 201 paired problems, IFEval used 539 paired prompts and EvalPlus used 541 paired tasks with three samples each.

[Evaluation protocol](theory/06_NAGI_V3_OMEGA_EMPIRICAL_CLOSURE.md) · [Raw results](experiments/receipts/omega_v3/)

<details>
<summary>View the full Omega comparison across coding, language modeling and held-out tasks</summary>

![Paired results for Omega and Unsloth UD-Q4_K_XL, including accuracy, divergence from BF16 and throughput](docs/figures/omega45_paired.png)

</details>

### What changes at lower bitrates?

- **Muse-Glimmer v2** outscored Unsloth UD-IQ2_XXS on LiveCodeBench (77.54% vs 76.09%) and trailed on IFEval strict prompts (90.17% vs 91.12%). [Five-suite comparison](docs/figures/crown5_nagi_v2_benchmark.png)
- **Muse-Glimmer VCQ** reached 88.37% EvalPlus pass@3 against 87.13% for AtomicChat GSQ-RCO-7950M. The comparison covers the full compiler pipeline. [VCQ results](experiments/receipts/e25_nagi_vcq_2p38/)
- **Qwen4 ACT** reduced WikiText-2 perplexity by 4.43% at IQ2_XXS and 1.38% at Q2_K_XL against the corresponding Unsloth builds. IQ4_XS was effectively tied (7.7014 vs 7.6934). [All three comparisons](experiments/receipts/e27_qwen4_3tier/)

> **Why we kept v2.** At 3.095 bits per weight, an experimental Omega build improved perplexity slightly but dropped from 85.41% to 83.61% on EvalPlus avg@3. We withheld that build. [Ablation results](docs/figures/omega45_3p095_ablation.png)

## Research

Nagi uses calibration data to estimate where rounding weights will change model outputs most. The compiler allocates bits across layers and adjusts quantized weights before export. Inference uses the standard llama.cpp kernels.

| Method | What it does | Paper | Citation |
|:---|:---|:---|:---|
| [CDQ and Omega](theory/06_NAGI_V3_OMEGA_EMPIRICAL_CLOSURE.md) | Refine weights using an estimate of how sensitive the output distribution is to rounding. | [PDF](paper/nagi_quant_theory_v3.pdf) | [DOI](https://doi.org/10.5281/zenodo.25729028) |
| [VCQ](theory/07_NAGI_SBDWR_VARIANCE_DECOMPOSITION_AND_TAIL_SAFETY.md) | Isolate channels with unusually large activations to limit their effect on neighboring weights. | [PDF](paper/vcq_virtual_constant_paper.pdf) | [DOI](https://doi.org/10.5281/zenodo.25777247) |
| [ACT](theory/08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md) | Combine activation importance and correlations to distribute a fixed bit budget across MoE layers. | [PDF](paper/nagi_act_moe_paper.pdf) | [DOI](https://doi.org/10.5281/zenodo.25834593) |

The [24 Lean modules](formal/) check mathematical claims under explicit assumptions. The [experiment registry](experiments/INDEX.md) and [raw measurements](experiments/receipts/) document how the models perform in practice.

<details>
<summary>Explore the 36 empirical findings, proof details and earlier experiments</summary>

- [Findings 1–34](theory/01_EMPIRICAL_SYNTHESIS.md) and [35–36 on Qwen4](theory/08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md)
- [Unified theory](theory/00_UNIFIED_THEORY.md) and [when proxy metrics fail](theory/04_PREDICTIVE_BRIDGE_AND_IDENTIFIABILITY.md)
- [Lean verification logs](formal/receipts/) and [source code](src/)
- [Archived tables for all 24 proof modules, 36 findings and historical benchmarks](https://github.com/nagisanzenin/nagi-quant/blob/a6e4781c6aebcc77b19066a9ec758024f6900564/README.md)

</details>

## Verify

From the repository root, run the Python tests with [uv](https://docs.astral.sh/uv/).

```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

With Lean 4.37.1 installed, recompile the 24 modules and refresh the logs for 318 axiom checks.

```bash
./formal/verify_all.sh
```

## Citation and support

[Duong Quan](https://orcid.org/0009-0008-1214-1528) · [INIT Labs](https://initlabs.si/) · [Apache-2.0](LICENSE)

Cite the paper for the method you use. Download BibTeX for [Nagi v3](https://nagisanzenin.github.io/research/nagi-quant/citation.bib), [VCQ](https://nagisanzenin.github.io/research/vcq/citation.bib) or [ACT](https://nagisanzenin.github.io/research/act/citation.bib).

Thanks to [Chris](https://github.com/scientist42-lab) for [reporting validation and inference mismatches](https://github.com/nagisanzenin/nagi-quant/issues/1) that led to the revised evaluation protocol.

Contributions help cover GPU time for experiments and model releases.

<details>
<summary>Funding addresses</summary>

**Bitcoin (BTC)**

```text
bc1qfzvtsvsrmgprqu0mh4stfsv6dszr0t9q8678q5
```

**Ethereum (ETH)**

```text
0x82d2FEb1B8C123961A021457007262022daa8d55
```

</details>

For compute sponsorships, hardware partnerships, or research collaborations, contact [duongquannn@gmail.com](mailto:duongquannn@gmail.com).
