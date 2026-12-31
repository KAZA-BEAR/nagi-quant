# Hugging Face GGUF Release & Discoverability Protocol (`nagi-quant`)

> **Purpose:** Mandatory packaging, metadata, runtime-resolver, and launch protocol for every public `nagisanzeninz/*-Nagi-GGUF` release on Hugging Face Hub. Derived from live Hugging Face API, OCI v2 manifest (`llama.cpp` / Ollama), and Top-10 competitor forensics (`2026-12-31`).
> **Companion Doc:** [`docs/GGUF_MARKET_META_AND_HARDWARE_TIERS.md`](GGUF_MARKET_META_AND_HARDWARE_TIERS.md) (pre-compile tier & hardware-bracket selection).
> **Automated Gate:** Run `python3 scripts/verify_hf_gguf_release.py <repo_id>` after every publish and require `0 FAIL` before announcing.

---

## 1. Hard Metadata Invariants (Zero-Invisibility Gate)

Every GGUF repository MUST declare complete YAML frontmatter matching its upstream base model so Hugging Face Hub search, task filters, LM Studio, and automated crawlers index the repo on minute zero.

1. **`pipeline_tag` Parity (Critical):** Copy the exact `pipeline_tag` of the upstream base model (e.g., `image-text-to-text` for multimodal VLMs like `Muse-Glimmer-1.5-30B` and `Qwen4-35B-A3B`; `text-generation` for text-only LLMs). Leaving `pipeline_tag` unset (`null`) makes the repository **completely invisible** under task-filtered HF search and leaderboard scrapers.
2. **`library_name: gguf`:** Always set explicitly in YAML frontmatter.
3. **`license` Parity:** Match the upstream base model's exact SPDX identifier (e.g., `apache-2.0`). Never leave `license: other` on an Apache-2.0 derivative — it filters the repo out of commercial-safe / permissive-license queries. Always include verbatim upstream `LICENSE` (plus `USAGE_POLICY.md` / `NOTICE` when required by upstream).
4. **Model Tree Lineage:**
   ```yaml
   base_model:
     - <org>/<base-model>
   base_model_relation: quantized
   quantized_by: nagisanzeninz
   ```
5. **High-Recall Discovery Tags:** Always include:
   - Format & runtime: `gguf`, `llama.cpp`, `quantized`, `quantization`, `imatrix`, `mixed-precision`
   - Architecture & family aliases (both hyphen and underscore forms used by HF/LM Studio): e.g. `muse-glimmer`, `muse_glimmer` or `qwen`, `qwen4`, `qwen4_moe`, `moe`
   - Modality & companion tags (when applicable): `multimodal`, `vision`, `mmproj`, `dflash2`, `speculative-decoding`
   - Bitrate & target consumer hardware brackets: `2-bit`, `4-bit`, `iq2_xxs`, `q2_k_xl`, `iq4_xs`, `12gb-vram`, `16gb-vram`, `24gb-vram`
   - Method & domain tags: `nagi-quant`, `nagi-vcq` / `nagi-e27`, `coding`, `math`, `reasoning`

---

## 2. File Naming, OCI Registry (`llama-server -hf` / Ollama) & Sharding Rules

Hugging Face exposes every GGUF repository through an OCI v2 manifest endpoint (`https://huggingface.co/v2/<repo>/manifests/<tag>`) used directly by `llama-server -hf <repo>:<tag>` and `ollama run hf.co/<repo>:<tag>`.

### 2.1 Filename Quant-Token Invariant (Apply on Day 0 — Before Publishing!)
- **Always end every primary `.gguf` filename with a standard HF-whitelisted quantization token** (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `Q2_K`, `Q2_K_XL`, `IQ3_XXS`, `IQ3_S`, `Q3_K_M`, `Q3_K_XL`, `IQ4_XS`, `IQ4_NL`, `Q4_K_M`, `Q4_K_XL`, `Q5_K_M`, `Q6_K`, `Q8_0`).
- **Never end a flagship filename solely in custom strings like `-4p50bpw.gguf` or `-2p38bpw.gguf`.** HF's OCI registry rejects non-standard tags with `HTTP 400: "The specified tag is not a valid quantization scheme"`, breaking `llama-server -hf <repo>:<tag>` and `ollama run hf.co/<repo>:<tag>`.
  - Good: `Model-Nagi-v3-Omega-4p50bpw-Q4_K_XL.gguf`, `Model-Nagi-VCQ-2p38bpw-IQ2_XS.gguf`.
- **Control `:latest` Resolution:** HF OCI resolves `:latest` to `Q4_K_M` if present; otherwise it falls back to the **first `.gguf` alphabetically**. Never allow an ultra-low-bit extreme tier to silently win `:latest` ahead of a daily-driver 4-bit/3-bit tier unless intentionally documented.

### 2.2 Single-File vs. Sharded GGUF (Ollama Compatibility Rule)
- Hugging Face's OCI endpoint returns **`HTTP 400`** to **Ollama** if a repo contains *only* sharded (`-00001-of-00002.gguf`) files (`"Ollama does not yet support pulling sharded GGUF via the registry"`), while `llama-server -hf` handles both single-file and sharded builds natively.
- **Decision rule for new releases:**
  - If total merged file size is **`< 50 GB`** (HF single-file LFS ceiling) and users do NOT need independent multi-tier shared-shard downloads, **ship single unsharded `.gguf` files at repo root** to unlock 1-command `ollama run hf.co/...` alongside `llama-server -hf` and LM Studio.
  - Note: `llama.cpp` tensor offload flags like `-ot "per_layer_token_embd=CPU"` match by **tensor name**, NOT shard boundaries — single-file GGUFs retain full CPU/GPU selective offload.
  - If shipping sharded tiers (e.g., to share a large `10.73 GiB` PLE Shard-2 across multiple GPU cores), keep every tier cleanly isolated in its own subfolder (`<Tier>/<Model>-<Tier>-00001-of-00002.gguf`) and never mix duplicate single + split copies under the same quant tag.

### 2.3 Zero-Breakage Rule for Live Releases
- **Once a GGUF repo has external traffic/citations, NEVER rename or delete existing `.gguf` filenames or shard folders** unless issuing an explicit major migration with owner approval — doing so breaks direct `resolve/main/...` links, `hf download` snippets in Reddit/GitHub/blogs, and user scripts.
- All post-release discoverability upgrades on live repos MUST be **strictly additive** (metadata, companion files, docs, collections) and leave every shipped weight byte bit-identical.

---

## 3. One-Stop-Shop Companion Packaging

Users who must visit another repo (`unsloth`, `ggml-org`) to fetch `mmproj` or `dflash` rarely return. Every release repo MUST bundle:

1. **Vision Projector (`mmproj-*.gguf`) at repo root** (for all multimodal base models) so both `llama.cpp`'s `find_best_sibling()` and HF's OCI manifest automatically resolve `mmprojFile`.
2. **Speculative Drafter (`dflash-*.gguf`) at repo root** alongside verbatim upstream `DFLASH_LICENSE` and `DFLASH_NOTICE`.
   - **Why repo root (NOT a sibling subfolder like `dflash/` or `MTP/`):** Mainline `llama.cpp` (`common/download.cpp`, `find_best_sibling()`) requires a sidecar's directory path to be a **prefix** of the primary model's directory path (`std::mismatch` check). A sidecar in `dflash/` or `MTP/` is silently skipped by `llama-server -hf ... --spec-type draft-dflash2`, whereas a sidecar at repo root matches models both at root and inside tier subfolders (`Nagi-E27-*/`). Meanwhile, `gguf_filename_is_model()` and HF's OCI resolver explicitly exclude `dflash-*` sidecars so they never hijack `:Q4_K_M` or `:latest`.
3. **Upstream Legal Files:** Verbatim `LICENSE` (+ `USAGE_POLICY.md` / `NOTICE` if upstream ships them).
4. **`SHA256SUMS` at repo root:** Full 64-char SHA-256 checksums for every `.gguf` file (including `mmproj` and `dflash`), generated directly from HF LFS OIDs and verified for 100% parity.

### Zero-Disk Streaming Upload Rule (256 GB Local Disk Discipline)
When mirroring upstream Apache-2.0 companion files (`mmproj`, `dflash`) from another HF repo without consuming local disk, stream directly from source `resolve/main/...` in bounded RAM chunks (e.g., `4 × 15 MiB` in flight) straight into the destination repo's LFS multipart upload URLs, asserting exact running `SHA-256 == upstream LFS oid` before calling `complete_multipart` and committing via `/api/models/<repo>/commit/main`.

---

## 4. Model Card (`README.md`) Conversion Architecture

1. **Above-the-Fold Hardware Value Prop:** Lead with concrete consumer VRAM brackets (`12 GB VRAM`, `16 GB VRAM`, `24 GB Mac`) and the strongest paired win (e.g., beats a larger competitor tier in less VRAM) before mathematical exposition.
2. **Cross-Link Banner at Top:** Link directly to the [NAGI-QUANT Flagship Stock-GGUF Releases Collection](https://huggingface.co/collections/nagisanzeninz/nagi-quant-flagship-stock-gguf-releases-6b35f795faf1e40e5735d8b0) and sibling flagship releases so high-traffic repos funnel users into newly launched repos.
3. **1-Command Quick Start First:**
   - Lead with copy-pasteable `llama-server -hf <repo>:<tag>` (or `-hff <file>` if a legacy filename lacks an OCI quant token), including `--no-mmproj` and `-ot` offload notes.
   - Include **LM Studio** (`lms get <repo>`) and **Ollama** (`ollama run hf.co/<repo>:<tag>` when single-file/supported).
   - Keep manual `hf download` + `llama-server -m` commands intact inside a collapsible `<details>` block so script users keep full instructions.
4. **Honest Scientific Disclosures:** Preserve full paired CIs, `p`-values, tie/regression disclosures, loop counts, and direct links to raw receipts + Lean 4 proofs in `nagisanzenin/nagi-quant`.

---

## 5. Hugging Face Ecosystem & Velocity Launch Checklist (48h `trendingScore` Window)

Hugging Face `trendingScore` weights **recent download + like velocity** over a short sliding window. Always complete Sections 1–4 and pass `scripts/verify_hf_gguf_release.py` **BEFORE** public announcements, then execute distribution inside a single synchronized launch window (`14:00–16:00 UTC`):

1. **HF Collection Hygiene:** Add ONLY verified flagship releases to [`nagisanzeninz/nagi-quant-flagship-stock-gguf-releases`](https://huggingface.co/collections/nagisanzeninz/nagi-quant-flagship-stock-gguf-releases-6b35f795faf1e40e5735d8b0). Never include failed early experiments or superseded ablations in the flagship collection.
2. **arXiv → Hugging Face Daily Papers:** Submit major method papers (`Nagi-Quant`, `Nagi-VCQ`, `Nagi-ACT`) to arXiv (`cs.LG`/`cs.CL`), claim them on HF Papers, and cite `https://arxiv.org/abs/<id>` in the model card (Zenodo DOIs alone are not indexed as HF Paper pages).
3. **Third-Party Verification & Discovery Spaces:** Open concise Model Requests / Discussions with repo URL, exact byte sizes, and paired receipts on:
   - `OpenEvals/local-llm-leaderboard` (highest-trust independent local quant leaderboard)
   - Active model-specific VRAM fit checkers (e.g., `dev72372672/*-which-quant-fits`, `paulccg/which-gguf`, model-specific quant comparison Spaces)
   - Optional: maintain a zero-GPU Static HTML/JS HF Space (`Nagi-Quant VRAM Fit & Command Generator`) declaring all flagship repos in its Space `models:` header so every model card displays an active sidebar Space.
4. **Base Model Community Discussions:** Post one clean `[Community GGUF]` technical thread on the upstream base model's Discussions tab (1 compact comparison table + 1 chart + 1-line `llama-server -hf` command).
5. **Hardware-First Community Launch:** Post simultaneously across `r/LocalLLaMA`, X/Twitter, and `llama.cpp` / local-LLM Discords leading with the exact consumer hardware unlock + verified benchmark delta, followed by the reproducible Lean 4 + receipt links.
