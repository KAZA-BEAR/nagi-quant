# GGUF Market Meta & Consumer Hardware Tier Forensics (`2026-12-30`)

> **Purpose:** Ground release-tier selection in real Hugging Face download demand, actual consumer GPU/Mac memory boundaries, and live header X-rays — avoiding awkward "no-man's-land" file sizes with low real-world practicality.
> **Snapshot Date:** `2026-12-30` (live Hugging Face Hub API + HTTP-Range GGUF header inspection + `r/LocalLLaMA` / HF Discussions audit).

---

## 1. Macro GGUF Market Share (`2025–2026`)

1. **`Qwen/Qwen4-35B-A3B` is the #1 GGUF Target on Hugging Face:**
   - `unsloth/Qwen4-35B-A3B-GGUF`: **`48,935,010`** 30-day downloads (`5,275` likes) — **#1 most-downloaded GGUF repo across all of Hugging Face**.
   - `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`: `21,114,061` downloads (`5,367` likes).
   - `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`: `12,648,693` downloads (`2,249` likes).
   - `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`: **`8,096,410`** downloads (`2,984` likes).
   - `lmstudio-community/Qwen4-35B-A3B-GGUF`: `2,920,615` downloads (`Q4_K_M`, `Q6_K`, `Q8_0`).
   - `ggml-org/Qwen4-35B-A3B-GGUF`: `2,436,680` downloads (`Q2_K`, `Q4_K`, `Q4_K_M`, `Q8_0`).
2. **Global Consumer Download Distribution by Bitrate (`r/LocalLLaMA` + HF Community Consensus):**
   - **4-bit (`Q4_K_M`, `UD-Q4_K_XL`, `UD-IQ4_XS`): `~60%–70%` of daily-driver usage.** Default for Ollama, LM Studio, and coding/agentic workflows because reasoning & tool-use fidelity stays near BF16.
   - **3-bit (`IQ3_XXS`, `IQ3_S`, `Q3_K_XL`, and `UD-Q2_K_XL` whose MoE core is `IQ3_XXS/IQ3_S`): `~20%–25%` of usage.** Fastest-growing 2026 tier, driven by `16 GB VRAM` cards (`RTX 4080S / 5070 Ti / 5060 Ti 16GB`) and `24 GB` long-context (`256K–512K`) setups.
   - **2-bit (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`): `~10%–15%` of usage.** Practical **only** when the file lands cleanly inside a major hardware threshold (`12 GB VRAM` or `24 GB` Apple Silicon); intermediate sizes between `12 GB` and `15 GB` suffer severe drop-off because `16 GB` users jump directly to 3-bit.

---

## 2. `Qwen4-35B-A3B` Dual-Shard Memory Reality & Live Unsloth Audit

Every `Qwen4-35B-A3B` GGUF from `UD-IQ2_XXS` through `UD-Q4_K_XL` uses a **two-shard split**:
- **`Shard 1` (`*-00001-of-00002.gguf`):** 40-layer hybrid DeltaNet/QSA + 256-expert MoE + `blk.40` MTP (**resides in GPU VRAM**).
- **`Shard 2` (`*-00002-of-00002.gguf`):** Per-Layer Embedding (PLE / Engram) lookup table — **identical `11,520,258,240 B` (`10.7291 GiB`) across all 10 tiers from `UD-IQ2_XXS` through `UD-Q4_K_XL`** (**streams from system RAM / NVMe with `0 GB` VRAM**).

### Live Commit Provenance & Tensor Layout Audit (`unsloth/Qwen4-35B-A3B-GGUF`)

| Tier | Shard 1 (`GPU VRAM`) | Total (`+10.73 GiB` PLE) | Unsloth Commit Date | Exact Live Layout (`blk.0..39`) | Real Consumer Hardware Bucket | Product & `E27` Verdict |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`UD-IQ4_XS`** | **`19.1073 GiB`** (`20,516,282,464 B`) | **`29.84 GiB`** | **`2026-12-07` (LEGACY! No UD 3.5!)** | `40/40` flat `IQ4_XS/IQ4_XS/Q4_K`; **`80 hc_up = Q6_K`**; `30 qkv_gate = Q5_K`; `out = Q6_K` | **`24 GB VRAM`** (RTX 3090 / 4090 / 4090D / 7900 XTX / R9700) & **`32 GB` Mac/PC** (`7/10` top HF Discussions `#109,#108,#97,#96`!) | **GOLDMINE #1 (Highest Practical Demand):** Unsloth left this on legacy Dec-7 (users literally requesting UD3.5 `IQ4_XS` in `#109`). Huge KLD/PPL win (`-25%..-45%` KL); tighter discrete benchmark margin (`+0.8..+1.8 pp`) due to proximity to BF16. |
| **`UD-Q2_K_XL`** *(vs `ISTA IQ3_XXS 14.47G`)* | **`15.0516 GiB`** (`16,161,538,144 B`) | **`25.78 GiB`** | `2026-12-28` (`UD 3.5`) | **`40/40` flat `IQ3_XXS` `gate/up`**, `24 IQ3_S + 16 IQ4_XS` `down`; **`120 shexp = Q5_K`**; `30 qkv_gate = Q5_K` | **`16 GB VRAM`** (RTX 4080S / 5070 Ti / 5060 Ti 16GB) full-VRAM `100–175 tok/s` daily driver | **GOLDMINE #2 (Best Practicality × SOTA Balance):** ~3× larger user base than 2-bit; flat `40/40 IQ3_XXS` + crushed `120 shexp Q5_K` give `E27` strong KLD & benchmark headroom (`+1.5..+2.5 pp`, `~92%–96%` Win). |
| **`UD-IQ2_XXS`** *(vs `ISTA IQ2_S 12.47G`)* | **`11.5453 GiB`** (`12,396,617,824 B`) | **`22.27 GiB`** | `2026-12-28` (`UD 3.5`) | Flat `blk.0..23` `IQ2_XXS/XS/XS`; `out = Q5_K`; `kv = Q6_K`; `qkv_gate = Q4_K`; diagonal-only (`R=I`) | **`12 GB VRAM`** (RTX 3060 / 4070 / 5070 12GB — #1 Steam) & **`24 GB` Apple Silicon Mac** (`22.27 GiB` = largest fit!) | **GOLDMINE #3 (2-Bit Sovereign & Highest SOTA Win%):** Highest benchmark win probability (**`98.37%`**, `+2.95 pp` vs Unsloth; **`97.87%`** vs ISTA while `-990 MB` smaller); 100% coded & verified (`E27` ready). |
| **`UD-IQ3_XXS`** | `16.1136 GiB` (`17,301,864,544 B`) | `26.84 GiB` | `2026-12-28` (`UD 3.5`) | `8 IQ3_XXS + 32 IQ3_S` `gate/up`, `shexp = Q8_0`, `attn_qo = Q6_K` | `24 GB VRAM` ultra-long-context (`256K–512K` KV) | Secondary niche (overflows `16 GB VRAM` by `> 1 GiB`). |
| **`UD-Q4_K_M`** | `22.0391 GiB` (`23,664,328,800 B`) | `32.77 GiB` | `2026-12-07` (Legacy) | `8 IQ4_XS + 24 Q4_K + 8 Q5_K`, `down = 32 Q5_K + 8 Q6_K`, all dense `Q8_0` | `24 GB` tight / `32 GB` VRAM + `36–48 GB` RAM | Very close to BF16; `UD-IQ4_XS` (`19.11 GiB`) gives better `24 GB` KV headroom. |
| **`UD-Q4_K_XL`** | `23.3730 GiB` (`25,096,552,544 B`) | `34.10 GiB` | `2026-12-28` (`UD 3.5`) | `24 Q4_K + 16 Q5_K` `gate/up`, `16 Q5_K + 24 Q6_K` `down`, **100% dense `Q8_0`** (`KL ~0.0096`) | `32 GB` RTX 5090 / `36–48 GB` MacBook Pro | **Skip initially:** Unlike `Muse-Glimmer-30B` (uniform `418× Q4_K`), Unsloth already pushed `Qwen4 UD-Q4_K_XL` near BF16 saturation (`KL ~0.0096`). |
| **`UD-IQ2_XS` / `UD-IQ2_S`** | `12.1070 GiB` / `13.0572 GiB` | `22.84` / `23.79 GiB` | Dec-28 / Dec-7 | Intermediate 2-bit sizes | **No-Man's-Land!** Overflows `12 GB VRAM` & `24 GB Mac`, while `16 GB VRAM` users pick `14.5–15.05 GiB` 3-bit | **DEPPRIORITIZED / SKIP:** Do not invest compile/benchmark budget in dead hardware brackets. |

---

## 3. Cross-Tier Transferability of `E27` (`Pillar XXIV` & `qwen4_e27_compiler.py`)

**Does moving from `11.55 GiB` to `15.05 GiB` (`q2_k_xl`) or `19.11 GiB` (`iq4_xs`) require a new Swarm or mathematical rewrite? NO.**

1. **What Transfers `100%` Unchanged:**
   - All 4 Lean 4 `Pillar XXIV` theorems (`T24a` two-source pooled `H_anchor`, `T24b` monotone deployed-stream fallback, `T24c` 40L zero-byte KKT sensitivity DP, `T24d` Law #34 `CV < 0.15` flat-spectrum gate & Law #33 `λ = 0`) are **bitrate-agnostic**.
   - All **`12/12` GPU-batched 2-pass Schur-CDQ packers** (`E27_SUPPORTED_QTYPES` in `src/nagi_quant/qwen4_e27_compiler.py`) ALREADY include `IQ3_XXS`, `IQ3_S`, `Q3_K`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` verified to **`0.000e+00`** max diff against upstream `gguf.quants.dequantize`.
   - The `911`-tensor `64 MiB`-slab streaming GGUF exporter (`data_start = 11,006,560`, `12 B` header slack, verbatim `70`-KV binary copy, `uint64` PLE preservation, `blk.40` MTP preservation) and the `106.4 GB` Modal Volume cache transfer **100% verbatim**.
2. **Minimal Local Delta Needed for `15.05 GiB` (`q2_k_xl`) / `19.11 GiB` (`iq4_xs`) (`~15–20 min` Local Patch, `$0.00` Cloud Spend):**
   - **Step A (~30 lines of config + pytest):** Register `"q2_k_xl"` (`16,161,538,144 B`) and `"iq4_xs"` (`20,516,282,464 B`) in `QWEN4_TIER_SPECS` and `scripts/modal_e27_qwen4.py` (`TIER_SHARD1_RELPATHS`, `TIER_EXACT_BYTES`), plus optional dense upgrade pass (`120 shexp Q5_K → Q8_0` on `15.05 GiB`; `80 hc_up Q6_K → Q8_0` + `30 qkv_gate Q5_K → Q8_0` on `19.11 GiB`, funded at `<= 0` net bytes inside the KKT budget).
   - **Step B (30-second local CPU script, `$0.00`):** Replace the analytical 4-bit entries in `GGML_REL_DISTORTION_CURVE` (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) with directly measured 2-pass Schur-CDQ `phi(q)` values on `blk.3` `unsloth_imatrix_xray.npz` (matching how `IQ2_XXS..IQ3_S` were measured in Thread 2).
   - **Step C (No Swarm Needed):** Re-run `.venv/bin/python -m pytest -q tests/test_e27_qwen4_single_shot.py` and `--dry-run`.

---

## 4. Recommended 3-Tier Practical Hardware Product Line (`Qwen4-35B-A3B-Nagi-E27-GGUF`)

All three tiers share **one single `10.73 GiB` `Shard-2` PLE file** on Hugging Face:
1. **`11.55 GiB` (`Nagi-E27-IQ2_XXS`)** — **`12 GB VRAM` GPU & `24 GB` Mac Sovereign** *(highest SOTA benchmark margin `+2.95 pp`, `98.37%` Post-Canary Win; 100% coded now)*.
2. **`15.05 GiB` (`Nagi-E27-IQ3_XXS / Q2_K_XL`)** — **`16 GB VRAM` Full-GPU Daily Driver** *(3× larger audience than 2-bit; flat `40/40 IQ3_XXS` + crushed `120 shexp Q5_K` arbitrage; `~92%–96%` Win)*.
3. **`19.11 GiB` (`Nagi-E27-IQ4_XS`)** — **`24 GB VRAM` (RTX 3090/4090) & `32 GB` Mac Mass-Market King** *(fills Unsloth's un-updated Dec-7 legacy gap requested in `#109`; largest real-world HF download volume)*.
