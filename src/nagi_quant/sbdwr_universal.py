"""Nagi-SBDWR Cross-Architecture Universality Datamining & Validation Engine (`E24-B`).

Evaluates 7 diverse small/medium open-weights LLMs spanning 4 scales (`1B -> 8B`), 5 architecture
families (`Qwen3`, `OLMo-2` [Post+QK-Norm], `Qwen2.5` [QKV-bias], `Llama/SmolLM2`, `OPT` [ReLU control]),
and 2 activation families (`SwiGLU` vs `ReLU`) on identical 5-domain text corpora (`Prose`, `Math`,
`Code`, `STEM`, `IFEval`) tokenized with each model's native tokenizer.

Reuses exact FP64 Terriberry streaming moments, Sherman-Morrison MMSE zero-bias multi-sink absorption,
Top-4 sparse Schur compensation, and real GGML (`IQ4_XS` / `IQ2_XXS`) codecs from `sbdwr_datamine.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from nagi_quant.post_rco_codecs import TYPE_IQ2_XXS, TYPE_IQ4_XS
from nagi_quant.sbdwr_datamine import (
    StreamingMomentAccumulator,
    analyze_interface,
    energy_lorenz_curve,
    run_real_ggml_quant_ablation,
    run_structured_pruning_benchmark,
    summarize_vec,
)

UNIVERSAL_DOMAINS: Tuple[str, ...] = ("general_prose", "math", "code", "stem", "ifeval_format")

DEFAULT_UNIVERSAL_MODELS: Tuple[str, ...] = (
    "Qwen/Qwen3-1.7B",
    "allenai/OLMo-2-0425-1B",
    "Qwen/Qwen2.5-1.5B",
    "HuggingFaceTB/SmolLM2-1.7B",
    "facebook/opt-1.3b",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
)


# ---------------------------------------------------------------------------
# 1. Deterministic 5-Domain Text Corpus Loader (Volume-Local, Zero Download!)
# ---------------------------------------------------------------------------


def _extract_texts_from_file(path: Path, max_items: int = 400) -> List[str]:
    """Extract clean text records from `.txt`, `.json`, or `.jsonl` benchmark files."""
    if not path.exists():
        return []
    out: List[str] = []
    suffix = path.suffix.lower()
    if suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        paras = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 120]
        if len(paras) < 20:
            paras = [raw[i : i + 1800].strip() for i in range(0, len(raw), 1800) if len(raw[i : i + 1800].strip()) >= 120]
        return paras[:max_items]
    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(out) >= max_items:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = _record_to_text(obj)
                if len(txt) >= 40:
                    out.append(txt)
        return out
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            return []
        items = data if isinstance(data, list) else (data.get("data") or data.get("questions") or data.get("items") or [])
        for obj in items[:max_items]:
            txt = _record_to_text(obj)
            if len(txt) >= 40:
                out.append(txt)
        return out
    return out


def _record_to_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj.strip()
    if not isinstance(obj, dict):
        return ""
    parts: List[str] = []
    for k in ("prompt", "question", "problem", "instruction", "text", "canonical_solution", "solution", "answer"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    if not parts:
        # Fallback: join string values
        for v in obj.values():
            if isinstance(v, str) and len(v.strip()) >= 30:
                parts.append(v.strip())
    return "\n\n".join(parts)


def load_five_domain_text_corpus(
    *,
    crown5_dir: Path = Path("/results/crown5_prep_v1"),
    bench_dir: Path = Path("/results/cache/benchmarks"),
) -> Dict[str, List[str]]:
    """Load 5 diverse text domains from cached Volume corpora (with deterministic fallback)."""
    dom_texts: Dict[str, List[str]] = {
        "general_prose": (
            _extract_texts_from_file(crown5_dir / "c4_val.txt", 300)
            + _extract_texts_from_file(crown5_dir / "wikitext2_test.txt", 300)
        ),
        "math": (
            _extract_texts_from_file(bench_dir / "math500_test.json", 300)
            + _extract_texts_from_file(bench_dir / "gsm8k_test.json", 300)
        ),
        "code": (
            _extract_texts_from_file(crown5_dir / "evalplus.jsonl", 300)
            + _extract_texts_from_file(bench_dir / "humaneval_test.json", 300)
        ),
        "stem": _extract_texts_from_file(bench_dir / "mmlu_pro_all_test_questions.json", 500),
        "ifeval_format": _extract_texts_from_file(crown5_dir / "ifeval.jsonl", 400),
    }
    return dom_texts


def build_disjoint_tokenized_splits(
    dom_texts: Mapping[str, Sequence[str]],
    tokenizer: Any,
    *,
    fit_per_domain: int = 16,
    val_per_domain: int = 10,
    seq_len: int = 512,
    seed: int = 202629,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly disjoint `(fit_ids, fit_doms, val_ids, val_doms)` of shape `[N, seq_len]`."""
    rng = random.Random(seed)
    fit_seqs: List[List[int]] = []
    fit_doms: List[int] = []
    val_seqs: List[List[int]] = []
    val_doms: List[int] = []

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = 0

    for d_idx, d_name in enumerate(UNIVERSAL_DOMAINS):
        texts = list(dom_texts.get(d_name, []))
        if not texts:
            raise RuntimeError(f"No texts available for domain {d_name!r}")
        rng.shuffle(texts)
        # Disjoint half-split on documents BEFORE tokenization -> zero document overlap!
        mid = max(1, len(texts) // 2)
        fit_docs = texts[:mid]
        val_docs = texts[mid:] if len(texts) > 1 else texts

        def _pack(docs: Sequence[str], target_n: int) -> List[List[int]]:
            buf: List[int] = []
            chunks: List[List[int]] = []
            doc_i = 0
            # Guard loop in case corpus is short
            max_iters = max(len(docs) * 4, target_n * 4)
            it = 0
            while len(chunks) < target_n and it < max_iters:
                txt = docs[doc_i % len(docs)]
                doc_i += 1
                it += 1
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if not ids:
                    continue
                buf.extend(ids)
                buf.append(int(eos_id))
                while len(buf) >= seq_len and len(chunks) < target_n:
                    chunks.append(buf[:seq_len])
                    buf = buf[seq_len:]
            while len(chunks) < target_n:
                # Pad last chunk only if corpus was extraordinarily tiny
                pad = (buf + [int(eos_id)] * seq_len)[:seq_len]
                chunks.append(pad)
            return chunks

        f_c = _pack(fit_docs, fit_per_domain)
        v_c = _pack(val_docs, val_per_domain)
        fit_seqs.extend(f_c)
        fit_doms.extend([d_idx] * len(f_c))
        val_seqs.extend(v_c)
        val_doms.extend([d_idx] * len(v_c))

    return (
        torch.tensor(fit_seqs, dtype=torch.long),
        torch.tensor(fit_doms, dtype=torch.int32),
        torch.tensor(val_seqs, dtype=torch.long),
        torch.tensor(val_doms, dtype=torch.int32),
    )


# ---------------------------------------------------------------------------
# 2. Architecture-Agnostic Layer/Projection Resolver (SwiGLU + ReLU + PostNorm)
# ---------------------------------------------------------------------------


def discover_transformer_projections(model: nn.Module) -> Tuple[List[nn.Linear], List[nn.Linear], List[nn.Linear], Dict[str, Any]]:
    """Locate per-layer `(ffn_down, attn_out, attn_q_in, arch_meta)` across HF CausalLM families."""
    # Support standard Llama/Qwen2/Qwen3/OLMo2/Mistral (`model.layers`) and OPT (`model.decoder.layers`)
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
    elif hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        layers = list(model.model.decoder.layers)
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = list(model.transformer.h)
    else:
        raise ValueError(f"Unsupported model layout: {type(model).__name__}")

    ffn_downs: List[nn.Linear] = []
    attn_outs: List[nn.Linear] = []
    attn_q_ins: List[nn.Linear] = []
    for layer in layers:
        # FFN output projection (`down_proj` for SwiGLU, `fc2` for OPT ReLU)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            ffn_downs.append(layer.mlp.down_proj)
        elif hasattr(layer, "fc2"):
            ffn_downs.append(layer.fc2)
        else:
            raise ValueError(f"Cannot locate FFN down projection in layer {type(layer).__name__}")

        # Attention output projection (`self_attn.o_proj` or `self_attn.out_proj`)
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            attn_outs.append(layer.self_attn.o_proj)
        elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "out_proj"):
            attn_outs.append(layer.self_attn.out_proj)
        else:
            raise ValueError(f"Cannot locate Attention output projection in layer {type(layer).__name__}")

        # Attention input projection (`self_attn.q_proj`)
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj"):
            attn_q_ins.append(layer.self_attn.q_proj)
        else:
            attn_q_ins.append(attn_outs[-1])  # Fallback for toy models without q_proj

    cfg = getattr(model, "config", None)
    act_name = getattr(cfg, "hidden_act", None) or getattr(cfg, "activation_function", "unknown")
    has_ffn_bias = ffn_downs[0].bias is not None
    has_attn_out_bias = attn_outs[0].bias is not None
    has_q_proj = hasattr(layers[0].self_attn, "q_proj")
    has_qk_norm = any(
        hasattr(layers[0].self_attn, attr)
        for attr in ("q_norm", "k_norm", "q_layernorm", "k_layernorm")
    )
    head_dim = int(getattr(cfg, "head_dim", 0) or (int(attn_outs[0].in_features) // max(int(getattr(cfg, "num_attention_heads", 1)), 1)))
    meta = {
        "model_class": type(model).__name__,
        "n_layer": len(layers),
        "d_model": int(ffn_downs[0].out_features),
        "d_ff": int(ffn_downs[0].in_features),
        "d_o": int(attn_outs[0].in_features),
        "d_q_in": int(attn_q_ins[0].in_features),
        "head_dim": head_dim,
        "has_q_proj": bool(has_q_proj),
        "activation": str(act_name),
        "has_ffn_down_bias": bool(has_ffn_bias),
        "has_attn_out_bias": bool(has_attn_out_bias),
        "has_qk_norm": bool(has_qk_norm),
        "is_qk_k_256_aligned": (int(ffn_downs[0].in_features) % 256 == 0) and (int(attn_outs[0].in_features) % 256 == 0),
    }
    return ffn_downs, attn_outs, attn_q_ins, meta


def choose_probe_layers(n_layer: int, n_probes: int = 6) -> List[int]:
    if n_layer <= n_probes:
        return list(range(n_layer))
    idx = sorted(set(int(round(i * (n_layer - 1) / float(n_probes - 1))) for i in range(n_probes)))
    return idx


# ---------------------------------------------------------------------------
# 3. Single-Model Full Datamining + Live Pruning & Real GGML Quant Benchmark
# ---------------------------------------------------------------------------


@torch.no_grad()
def datamine_hf_model(
    model: nn.Module,
    fit_ids: torch.Tensor,
    fit_doms: torch.Tensor,
    val_ids: torch.Tensor,
    val_doms: torch.Tensor,
    *,
    model_name: str,
    device: torch.device,
    batch_size: int = 4,
    n_probes: int = 6,
    cdq_passes: int = 1,
    seed: int = 202629,
    run_quant: bool = True,
    run_prune: bool = True,
    run_qproj_quant: bool = True,
) -> Dict[str, Any]:
    """Run full-depth SBDWR neuron census + 6-layer live pruning & GGML quant validation on any HF CausalLM."""
    t0 = time.time()
    model.eval()
    ffn_downs, attn_outs, attn_q_ins, meta = discover_transformer_projections(model)
    n_layer = meta["n_layer"]
    d_ff = meta["d_ff"]
    d_o = meta["d_o"]
    d_q_in = meta["d_q_in"]
    use_q_proj = bool(meta["has_q_proj"])
    probe_layers = choose_probe_layers(n_layer, n_probes=n_probes)
    probe_set = set(probe_layers)

    n_fit_seqs, seq_len = int(fit_ids.shape[0]), int(fit_ids.shape[1])
    n_val_seqs = int(val_ids.shape[0])
    total_fit_tok = n_fit_seqs * seq_len
    total_val_tok = n_val_seqs * seq_len

    # ---------------- Pass 1: Exact FP64 4th-order streaming moments across ALL layers ----------------
    acc_ff: List[StreamingMomentAccumulator] = [
        StreamingMomentAccumulator(d_ff, 5, device, total_fit_tok, sample_tokens=min(2048, total_fit_tok), seed=seed + il * 10 + 1)
        for il in range(n_layer)
    ]
    acc_ao: List[StreamingMomentAccumulator] = [
        StreamingMomentAccumulator(d_o, 5, device, total_fit_tok, sample_tokens=min(2048, total_fit_tok), seed=seed + il * 10 + 2)
        for il in range(n_layer)
    ]
    acc_qi: Dict[int, StreamingMomentAccumulator] = (
        {
            il: StreamingMomentAccumulator(d_q_in, 5, device, total_fit_tok, sample_tokens=min(2048, total_fit_tok), seed=seed + il * 10 + 3)
            for il in probe_layers
        }
        if use_q_proj
        else {}
    )
    cur_dom_tok: Dict[str, torch.Tensor] = {}

    handles: List[Any] = []
    for il in range(n_layer):
        def _make_hook(acc: StreamingMomentAccumulator) -> Any:
            def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
                x = inputs[0].detach().reshape(-1, acc.dim)
                acc.update(x, cur_dom_tok["d"])
            return _hook
        handles.append(ffn_downs[il].register_forward_pre_hook(_make_hook(acc_ff[il])))
        handles.append(attn_outs[il].register_forward_pre_hook(_make_hook(acc_ao[il])))
        if il in acc_qi:
            handles.append(attn_q_ins[il].register_forward_pre_hook(_make_hook(acc_qi[il])))

    try:
        for b0 in range(0, n_fit_seqs, batch_size):
            b1 = min(n_fit_seqs, b0 + batch_size)
            inp = fit_ids[b0:b1].to(device)
            d_rep = fit_doms[b0:b1].to(device).repeat_interleave(seq_len)
            cur_dom_tok["d"] = d_rep
            _ = model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    mom_ff_all = [a.finalize() for a in acc_ff]
    mom_ao_all = [a.finalize() for a in acc_ao]
    mom_qi_probe = {il: a.finalize() for il, a in acc_qi.items()}
    del acc_ff, acc_ao, acc_qi

    # Compute lightweight all-layer census + Lorenz summary BEFORE unloading model
    all_layer_census: List[Dict[str, Any]] = []
    for il in range(n_layer):
        mf = mom_ff_all[il]
        ma = mom_ao_all[il]
        wf_n2 = ffn_downs[il].weight.detach().float().square().sum(dim=0).double()
        wa_n2 = attn_outs[il].weight.detach().float().square().sum(dim=0).double()

        def _lite_summary(m: Mapping[str, torch.Tensor], w2: torch.Tensor) -> Dict[str, Any]:
            dim = int(m["var"].numel())
            var = m["var"]
            h_d = m["h_diag"]
            dc = m["dc_frac"]
            kurt = m["kurtosis"]
            m4m2 = m["m4_over_m2"]
            max_a = m["max_abs"]
            mv = m["minimax_var"]
            med_v = float(torch.median(var).item())
            e_v = w2 * var
            e_h = w2 * h_d
            w_dc = float((w2 * m["mean"].square()).sum().item() / max(float(e_h.sum().item()), 1e-30))
            return {
                "dim": dim,
                "solid_zero_frac": round(float((max_a == 0.0).double().mean().item()), 6),
                "exact_zero_tok_gt90_frac": round(float((m["exact_zero_frac"] > 0.90).double().mean().item()), 6),
                "dead_var_rel_1e2_frac": round(float((var < 1e-2 * max(med_v, 1e-18)).double().mean().item()), 6),
                "high_dc_50_frac": round(float((dc > 0.50).double().mean().item()), 6),
                "high_dc_80_frac": round(float((dc > 0.80).double().mean().item()), 6),
                "heavy_tail_k100_frac": round(float((kurt > 100.0).double().mean().item()), 6),
                "rare_specialist_flap_blindspot_cnt": int(((kurt > 50.0) & (m4m2 > 5.0 * max(med_v, 1e-18)) & (var < max(med_v, 1e-18))).sum().item()),
                "domain_shifter_1x_frac": round(float((m["max_dom_shift_sq"] > var.clamp_min(1e-18)).double().mean().item()), 6),
                "weighted_dc_trace_frac": round(w_dc, 6),
                "lorenz_var_bot10": energy_lorenz_curve(e_v, (0.10, 0.20)),
                "lorenz_h_bot10": energy_lorenz_curve(e_h, (0.10, 0.20)),
                "med_bias_ratio_p50": round(float(torch.median(m["med_bias_ratio"]).item()), 5),
                "crossover_lstar_p50": round(float(torch.median(m["crossover_lstar"]).item()), 2),
                "kurtosis_p99": summarize_vec(kurt)["p99"],
            }

        all_layer_census.append({
            "il": il,
            "ffn_down": _lite_summary(mf, wf_n2),
            "attn_out": _lite_summary(ma, wa_n2),
        })

    # ---------------- Pass 2: Exact Centered Sigma + Held-Out X_val on 6 Probe Layers ----------------
    sig_ff_cpu: Dict[int, torch.Tensor] = {il: torch.zeros((d_ff, d_ff), dtype=torch.float32) for il in probe_layers}
    sig_ao_cpu: Dict[int, torch.Tensor] = {il: torch.zeros((d_o, d_o), dtype=torch.float32) for il in probe_layers}
    sig_qi_cpu: Dict[int, torch.Tensor] = {il: torch.zeros((d_q_in, d_q_in), dtype=torch.float32) for il in probe_layers} if use_q_proj else {}
    mu_ff_gpu: Dict[int, torch.Tensor] = {il: mom_ff_all[il]["mean"].to(device=device, dtype=torch.float32) for il in probe_layers}
    mu_ao_gpu: Dict[int, torch.Tensor] = {il: mom_ao_all[il]["mean"].to(device=device, dtype=torch.float32) for il in probe_layers}
    mu_qi_gpu: Dict[int, torch.Tensor] = {il: mom_qi_probe[il]["mean"].to(device=device, dtype=torch.float32) for il in probe_layers} if use_q_proj else {}

    handles2: List[Any] = []
    for il in probe_layers:
        def _mk_sig_hook(il_k: int, target_dict: Dict[int, torch.Tensor], mu_g: torch.Tensor, dim_k: int) -> Any:
            def _h(_m: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
                c = inputs[0].detach().reshape(-1, dim_k).float() - mu_g[None, :]
                target_dict[il_k].add_((c.T @ c).cpu())
            return _h
        handles2.append(ffn_downs[il].register_forward_pre_hook(_mk_sig_hook(il, sig_ff_cpu, mu_ff_gpu[il], d_ff)))
        handles2.append(attn_outs[il].register_forward_pre_hook(_mk_sig_hook(il, sig_ao_cpu, mu_ao_gpu[il], d_o)))
        if use_q_proj:
            handles2.append(attn_q_ins[il].register_forward_pre_hook(_mk_sig_hook(il, sig_qi_cpu, mu_qi_gpu[il], d_q_in)))

    try:
        for b0 in range(0, n_fit_seqs, batch_size):
            b1 = min(n_fit_seqs, b0 + batch_size)
            _ = model(input_ids=fit_ids[b0:b1].to(device), use_cache=False)
    finally:
        for h in handles2:
            h.remove()

    for il in probe_layers:
        sig_ff_cpu[il].div_(float(max(total_fit_tok, 1)))
        sig_ff_cpu[il] = 0.5 * (sig_ff_cpu[il] + sig_ff_cpu[il].T)
        sig_ao_cpu[il].div_(float(max(total_fit_tok, 1)))
        sig_ao_cpu[il] = 0.5 * (sig_ao_cpu[il] + sig_ao_cpu[il].T)
        if use_q_proj:
            sig_qi_cpu[il].div_(float(max(total_fit_tok, 1)))
            sig_qi_cpu[il] = 0.5 * (sig_qi_cpu[il] + sig_qi_cpu[il].T)

    # Capture held-out X_val on CPU for the 6 probe layers
    val_ff_cpu: Dict[int, torch.Tensor] = {il: torch.empty((total_val_tok, d_ff), dtype=torch.bfloat16) for il in probe_layers}
    val_ao_cpu: Dict[int, torch.Tensor] = {il: torch.empty((total_val_tok, d_o), dtype=torch.bfloat16) for il in probe_layers}
    val_qi_cpu: Dict[int, torch.Tensor] = {il: torch.empty((total_val_tok, d_q_in), dtype=torch.bfloat16) for il in probe_layers} if use_q_proj else {}
    val_cursor = {"pos": 0}

    handles3: List[Any] = []
    for il in probe_layers:
        def _mk_val_hook(il_k: int, target_dict: Dict[int, torch.Tensor], dim_k: int) -> Any:
            def _h(_m: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
                x = inputs[0].detach().reshape(-1, dim_k).to(dtype=torch.bfloat16).cpu()
                p0 = val_cursor["pos"]
                target_dict[il_k][p0 : p0 + int(x.shape[0])] = x
            return _h
        handles3.append(ffn_downs[il].register_forward_pre_hook(_mk_val_hook(il, val_ff_cpu, d_ff)))
        handles3.append(attn_outs[il].register_forward_pre_hook(_mk_val_hook(il, val_ao_cpu, d_o)))
        if use_q_proj:
            handles3.append(attn_q_ins[il].register_forward_pre_hook(_mk_val_hook(il, val_qi_cpu, d_q_in)))

    try:
        for b0 in range(0, n_val_seqs, batch_size):
            b1 = min(n_val_seqs, b0 + batch_size)
            _ = model(input_ids=val_ids[b0:b1].to(device), use_cache=False)
            val_cursor["pos"] += (b1 - b0) * seq_len
    finally:
        for h in handles3:
            h.remove()

    # Copy probe weights & moments to CPU, then FREE THE ENTIRE MODEL FROM GPU VRAM!
    probe_w_ff: Dict[int, torch.Tensor] = {il: ffn_downs[il].weight.detach().to(dtype=torch.bfloat16).cpu() for il in probe_layers}
    probe_w_ao: Dict[int, torch.Tensor] = {il: attn_outs[il].weight.detach().to(dtype=torch.bfloat16).cpu() for il in probe_layers}
    probe_w_qi: Dict[int, torch.Tensor] = {il: attn_q_ins[il].weight.detach().to(dtype=torch.bfloat16).cpu() for il in probe_layers} if use_q_proj else {}
    probe_mom_ff: Dict[int, Dict[str, torch.Tensor]] = {
        il: {k: v.cpu() for k, v in mom_ff_all[il].items()} for il in probe_layers
    }
    probe_mom_ao: Dict[int, Dict[str, torch.Tensor]] = {
        il: {k: v.cpu() for k, v in mom_ao_all[il].items()} for il in probe_layers
    }
    probe_mom_qi: Dict[int, Dict[str, torch.Tensor]] = (
        {il: {k: v.cpu() for k, v in mom_qi_probe[il].items()} for il in probe_layers} if use_q_proj else {}
    )
    del mom_ff_all, mom_ao_all, mom_qi_probe, mu_ff_gpu, mu_ao_gpu, mu_qi_gpu, ffn_downs, attn_outs, attn_q_ins
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- Pass 3: Probe Analysis + Live Pruning & Real GGML Quantization on Free GPU ----------------
    dom_val_tok = val_doms.to(device).repeat_interleave(seq_len)
    probe_reports: Dict[str, Any] = {}

    # Compute exact QK_K=256 aligned 10% and 20% prune counts for this model's d_ff!
    p10 = max(256, (int(round(0.10 * d_ff)) // 256) * 256)
    p20 = max(256, (int(round(0.20 * d_ff)) // 256) * 256)
    prune_counts = tuple(sorted(set(c for c in (p10, p20) if 0 < c < d_ff)))
    can_ggml_ff = (d_ff % 256 == 0)
    can_ggml_ao = (d_o % 256 == 0)

    for il in probe_layers:
        key = f"L{il:02d}"
        w_ff = probe_w_ff[il].to(device)
        sig_ff = sig_ff_cpu[il].to(device)
        xval_ff = val_ff_cpu[il].to(device)
        m_ff = {k: v.to(device) for k, v in probe_mom_ff[il].items()}

        rep_ff = analyze_interface(
            m_ff, sig_ff, w_ff.float().square().sum(dim=0).double(),
            X_val_iface=xval_ff, dom_val_iface=dom_val_tok,
            sink_block_size=min(256, d_ff), compute_full_alpha=(d_ff <= 8192),
        )
        pr_ff = None
        if run_prune and prune_counts:
            pr_ff = run_structured_pruning_benchmark(
                w_ff, m_ff, sig_ff, xval_ff, dom_val_tok,
                prune_counts=prune_counts, sink_block_size=min(256, d_ff), chunk_tokens=4096,
            )
        q_ff = None
        if run_quant and can_ggml_ff:
            q_ff = run_real_ggml_quant_ablation(
                w_ff, m_ff["mean"], sig_ff, xval_ff, dom_val_tok,
                qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS), sink_block_size=256,
                cdq_passes=cdq_passes, chunk_tokens=4096, include_perm_pack=True,
            )
        del w_ff, sig_ff, xval_ff, m_ff

        w_ao = probe_w_ao[il].to(device)
        sig_ao = sig_ao_cpu[il].to(device)
        xval_ao = val_ao_cpu[il].to(device)
        m_ao = {k: v.to(device) for k, v in probe_mom_ao[il].items()}
        rep_ao = analyze_interface(
            m_ao, sig_ao, w_ao.float().square().sum(dim=0).double(),
            X_val_iface=xval_ao, dom_val_iface=dom_val_tok,
            sink_block_size=min(256, d_o), compute_full_alpha=(d_o <= 8192),
        )
        q_ao = None
        if run_quant and can_ggml_ao:
            q_ao = run_real_ggml_quant_ablation(
                w_ao, m_ao["mean"], sig_ao, xval_ao, dom_val_tok,
                qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS), sink_block_size=256,
                cdq_passes=cdq_passes, chunk_tokens=4096, include_perm_pack=False,
                head_dim_for_wreath=int(meta.get("head_dim", 0)) or None,
            )
        del w_ao, sig_ao, xval_ao, m_ao

        rep_qi = None
        q_qi = None
        if use_q_proj and (d_q_in % 256 == 0):
            w_qi = probe_w_qi[il].to(device)
            sig_qi = sig_qi_cpu[il].to(device)
            xval_qi = val_qi_cpu[il].to(device)
            m_qi = {k: v.to(device) for k, v in probe_mom_qi[il].items()}
            rep_qi = analyze_interface(
                m_qi, sig_qi, w_qi.float().square().sum(dim=0).double(),
                X_val_iface=xval_qi, dom_val_iface=dom_val_tok,
                sink_block_size=min(256, d_q_in), compute_full_alpha=(d_q_in <= 8192),
            )
            if run_quant and run_qproj_quant:
                q_qi = run_real_ggml_quant_ablation(
                    w_qi, m_qi["mean"], sig_qi, xval_qi, dom_val_tok,
                    qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS), sink_block_size=256,
                    cdq_passes=cdq_passes, chunk_tokens=4096, include_perm_pack=False,
                )
            del w_qi, sig_qi, xval_qi, m_qi

        probe_reports[key] = {
            "ffn_down_analysis": rep_ff,
            "attn_out_analysis": rep_ao,
            "attn_in_qproj_analysis": rep_qi,
            "ffn_down_pruning": pr_ff,
            "ffn_down_quant": q_ff,
            "attn_out_quant": q_ao,
            "attn_in_qproj_quant": q_qi,
        }

    # Global cross-layer summary for this model
    def _mean_field(iface: str, fld: str) -> float:
        return round(float(np.mean([r[iface][fld] for r in all_layer_census])), 6)

    val_a256_ff = [
        (probe_reports[f"L{il:02d}"]["ffn_down_analysis"]["sink_capacity"].get("heldout_top256") or {}).get("val_alpha_eff", 0.0)
        for il in probe_layers
    ]
    val_a256_ao = [
        (probe_reports[f"L{il:02d}"]["attn_out_analysis"]["sink_capacity"].get("heldout_top256") or {}).get("val_alpha_eff", 0.0)
        for il in probe_layers
    ]

    summary = {
        "ffn_down": {
            "total_neurons": n_layer * d_ff,
            "mean_solid_zero_frac": _mean_field("ffn_down", "solid_zero_frac"),
            "mean_exact_zero_tok_gt90_frac": _mean_field("ffn_down", "exact_zero_tok_gt90_frac"),
            "mean_dead_var_rel_1e2_frac": _mean_field("ffn_down", "dead_var_rel_1e2_frac"),
            "mean_high_dc_50_frac": _mean_field("ffn_down", "high_dc_50_frac"),
            "mean_heavy_tail_k100_frac": _mean_field("ffn_down", "heavy_tail_k100_frac"),
            "total_rare_specialist_flap_blindspots": sum(r["ffn_down"]["rare_specialist_flap_blindspot_cnt"] for r in all_layer_census),
            "mean_domain_shifter_1x_frac": _mean_field("ffn_down", "domain_shifter_1x_frac"),
            "mean_weighted_dc_trace_frac": _mean_field("ffn_down", "weighted_dc_trace_frac"),
            "median_probe_val_alpha256": round(float(np.median(val_a256_ff)), 3),
        },
        "attn_out": {
            "total_channels": n_layer * d_o,
            "mean_solid_zero_frac": _mean_field("attn_out", "solid_zero_frac"),
            "mean_dead_var_rel_1e2_frac": _mean_field("attn_out", "dead_var_rel_1e2_frac"),
            "mean_high_dc_50_frac": _mean_field("attn_out", "high_dc_50_frac"),
            "mean_weighted_dc_trace_frac": _mean_field("attn_out", "weighted_dc_trace_frac"),
            "median_probe_val_alpha256": round(float(np.median(val_a256_ao)), 3),
        },
    }

    wall_s = round(time.time() - t0, 2)
    print(
        f"[sbdwr-univ] {model_name} ({meta['model_class']}, {meta['activation']}, {n_layer}L d_ff={d_ff}) | "
        f"zero={summary['ffn_down']['mean_solid_zero_frac']*100:.2f}% "
        f"zeroTok>90={summary['ffn_down']['mean_exact_zero_tok_gt90_frac']*100:.1f}% "
        f"deadV={summary['ffn_down']['mean_dead_var_rel_1e2_frac']*100:.1f}% "
        f"hiDC50={summary['ffn_down']['mean_high_dc_50_frac']*100:.1f}% "
        f"dcTr={summary['ffn_down']['mean_weighted_dc_trace_frac']*100:.1f}% "
        f"spec={summary['ffn_down']['total_rare_specialist_flap_blindspots']} "
        f"valA256={summary['ffn_down']['median_probe_val_alpha256']:.1f} | {wall_s:.1f}s",
        flush=True,
    )

    return {
        "model_name": model_name,
        "meta": meta,
        "split": {"fit_tokens": total_fit_tok, "val_tokens": total_val_tok, "seq_len": seq_len},
        "probe_layers": probe_layers,
        "wall_s": wall_s,
        "summary": summary,
        "all_layer_census": all_layer_census,
        "probes": probe_reports,
    }


def run_universal_sweep(
    *,
    models: Sequence[str] = DEFAULT_UNIVERSAL_MODELS,
    out_dir: Path,
    crown5_dir: Path = Path("/results/crown5_prep_v1"),
    bench_dir: Path = Path("/results/cache/benchmarks"),
    fit_per_domain: int = 16,
    val_per_domain: int = 10,
    seq_len: int = 512,
    n_probes: int = 6,
    cdq_passes: int = 1,
    seed: int = 202629,
    run_qproj_quant: bool = True,
) -> Dict[str, Any]:
    """Run multi-architecture SBDWR sweep across all specified HuggingFace models."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    dom_texts = load_five_domain_text_corpus(crown5_dir=crown5_dir, bench_dir=bench_dir)
    print(
        "[sbdwr-univ] Loaded 5-domain text corpus:",
        {k: len(v) for k, v in dom_texts.items()},
        flush=True,
    )

    all_results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    for m_id in models:
        slug = m_id.replace("/", "__")
        try:
            print(f"[sbdwr-univ] Loading {m_id} ...", flush=True)
            tok = AutoTokenizer.from_pretrained(m_id, trust_remote_code=False)
            fit_ids, fit_doms, val_ids, val_doms = build_disjoint_tokenized_splits(
                dom_texts, tok,
                fit_per_domain=fit_per_domain,
                val_per_domain=val_per_domain,
                seq_len=seq_len,
                seed=seed,
            )
            model = AutoModelForCausalLM.from_pretrained(
                m_id,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).to(device)
            bs = 2 if ("8B" in m_id or "7B" in m_id) else 4
            rep = datamine_hf_model(
                model, fit_ids, fit_doms, val_ids, val_doms,
                model_name=m_id, device=device, batch_size=bs,
                n_probes=n_probes, cdq_passes=cdq_passes, seed=seed,
                run_qproj_quant=run_qproj_quant,
            )
            all_results[m_id] = rep
            p_out = models_dir / f"{slug}.json"
            p_tmp = p_out.with_suffix(".json.tmp")
            p_tmp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            p_tmp.replace(p_out)
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            print(f"[sbdwr-univ] ERROR on {m_id}: {err_msg}", flush=True)
            errors[m_id] = err_msg
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    combined = {
        "experiment": "E24B_Nagi_SBDWR_Universal_7Models",
        "models_requested": list(models),
        "models_completed": list(all_results.keys()),
        "errors": errors,
        "total_wall_s": round(time.time() - t0, 2),
        "models": all_results,
    }
    out_json = out_dir / "sbdwr_universal_7models.json"
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    tmp.replace(out_json)
    print(
        f"[sbdwr-univ] ALL DONE ({len(all_results)}/{len(models)} models) in {combined['total_wall_s']:.1f}s -> {out_json}",
        flush=True,
    )
    return combined


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Nagi-SBDWR E24-B Universal 7-Model Cross-Architecture Sweep")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", type=str, default=",".join(DEFAULT_UNIVERSAL_MODELS))
    p.add_argument("--crown5-dir", type=Path, default=Path("/results/crown5_prep_v1"))
    p.add_argument("--bench-dir", type=Path, default=Path("/results/cache/benchmarks"))
    p.add_argument("--fit-per-domain", type=int, default=16)
    p.add_argument("--val-per-domain", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-probes", type=int, default=6)
    p.add_argument("--cdq-passes", type=int, default=1)
    p.add_argument("--seed", type=int, default=202629)
    p.add_argument("--skip-qproj-quant", action="store_true")
    args = p.parse_args(argv)
    m_list = [m.strip() for m in args.models.split(",") if m.strip()]
    run_universal_sweep(
        models=m_list,
        out_dir=args.out_dir,
        crown5_dir=args.crown5_dir,
        bench_dir=args.bench_dir,
        fit_per_domain=args.fit_per_domain,
        val_per_domain=args.val_per_domain,
        seq_len=args.seq_len,
        n_probes=args.n_probes,
        cdq_passes=args.cdq_passes,
        seed=args.seed,
        run_qproj_quant=not bool(args.skip_qproj_quant),
    )


if __name__ == "__main__":
    main()
