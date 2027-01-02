"""Comprehensive unit tests for Glimmer V4 Stock-GGUF Compiler (`src/nagi_quant/glimmer_v4.py`)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nagi_quant.apex_ldlq import apply_lw_shrinkage, prepare_ldlq_cholesky
from nagi_quant.glimmer_v4 import (
    E25_EXACT_CAP_BYTES,
    V4_CANARY_LAYERS,
    V4_D_FF,
    V4_D_FF_P19,
    V4_D_MODEL,
    V4_HEAD_DIM,
    V4_HEADER_AND_NORM_BYTES,
    V4_N_HEAD,
    V4_N_HEAD_KV,
    V4_N_LAYER,
    V4_TOKEN_EMBD_IQ3_S_BYTES,
    V4_VOCAB,
    _polish_wo_sink_subblocks_frozen_r,
    assemble_glimmer_v4_gguf,
    boost_worst_domain_weights,
    cdq_passes_for_qtype,
    compile_ffn_p19_pruned,
    compute_glimmer_v4_plan_bytes,
    eta_for_qtype,
    export_tier1_layer_sketch_npz,
    is_global_nope,
    layer_tail_tolerances,
    quantize_token_embd_iq3_s,
    quantize_wo_p18_centered_sub32,
    run_glimmer_v4_compile,
    shrink_once_for_qtype,
    solve_glimmer_v4_kkt_dp,
)
from nagi_quant.nagi_v3_omega import (
    OMEGA_DOMAIN_WEIGHTS,
    _quantize_matrix_omega,
    _rms_norm,
    apply_wreath_monomial_gqa_gauge,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_BF16,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
    read_gguf_index,
    read_tensor_raw,
    unpack_super_d,
)
from nagi_quant.sbdwr_q2_upgrade import derive_centered_sigma_psd


# ---------------------------------------------------------------------------
# 1. Constants, T24g Adaptive Shrinkage, CDQ Schedule & T25b Tail Guards
# ---------------------------------------------------------------------------


def test_constants_and_global_nope_schedule() -> None:
    assert E25_EXACT_CAP_BYTES == 8_288_722_720
    assert V4_HEADER_AND_NORM_BYTES == 18_755_872
    assert V4_TOKEN_EMBD_IQ3_S_BYTES == 577_857_280
    assert (V4_VOCAB * V4_D_MODEL // 256) * BLOCK_SPECS_ALL[TYPE_IQ3_S][1] == V4_TOKEN_EMBD_IQ3_S_BYTES
    assert BLOCK_SPECS_ALL[TYPE_IQ3_S] == BLOCK_SPECS_ALL[TYPE_Q3_K]
    nope_layers = [il for il in range(V4_N_LAYER) if is_global_nope(il)]
    assert len(nope_layers) == 13
    assert nope_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
    assert set(V4_CANARY_LAYERS) == {0, 1, 3, 11, 27, 45}


def test_eta_and_cdq_passes_for_qtype_zero_double_shrinkage() -> None:
    assert eta_for_qtype(TYPE_IQ2_XXS) == pytest.approx(0.28)
    assert eta_for_qtype(TYPE_IQ2_XS) == pytest.approx(0.28)
    assert eta_for_qtype(TYPE_IQ2_S) == pytest.approx(0.35)
    assert eta_for_qtype(TYPE_IQ3_XXS) == pytest.approx(0.45)
    assert eta_for_qtype(TYPE_IQ3_S) == pytest.approx(0.45)
    for q4 in (TYPE_Q8_0, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_IQ4_XS):
        assert eta_for_qtype(q4) == pytest.approx(0.62)
        assert cdq_passes_for_qtype(q4) == 1
    for q_low in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S):
        assert cdq_passes_for_qtype(q_low) == 2

    gen = torch.Generator().manual_seed(42)
    X = torch.randn(64, 32, generator=gen)
    H_raw = (X.T @ X) / 64.0
    H_once = shrink_once_for_qtype(H_raw, TYPE_Q4_K)
    H_expected = apply_lw_shrinkage(H_raw, 0.62)
    H_double_bug = apply_lw_shrinkage(apply_lw_shrinkage(H_raw, 0.28), 0.62)
    assert torch.allclose(H_once, H_expected, atol=1e-7)
    assert float((H_once - H_double_bug).abs().max().item()) > 1e-3


def test_layer_tail_tolerances_and_boost_worst_domain_weights() -> None:
    for il in range(V4_N_LAYER):
        d_tol, p_tol, l_tol = layer_tail_tolerances(il)
        assert d_tol == pytest.approx(1.02)
        if il % 4 == 3:
            assert (p_tol, l_tol) == pytest.approx((1.05, 1.10))
        else:
            assert (p_tol, l_tol) == pytest.approx((1.15, 1.15))

    # Worst domain at floor pi[4] == 0.10 MUST still strictly increase while keeping all >= 0.10!
    pi_b4 = boost_worst_domain_weights(OMEGA_DOMAIN_WEIGHTS, [0.95, 0.98, 0.99, 1.00, 1.06])
    assert sum(pi_b4) == pytest.approx(1.0, abs=1e-12)
    assert min(pi_b4) >= 0.10 - 1e-12
    assert pi_b4[4] > OMEGA_DOMAIN_WEIGHTS[4] + 0.03

    # Worst domain at pi[0] == 0.30 MUST preserve pi[4] >= 0.10!
    pi_b0 = boost_worst_domain_weights(OMEGA_DOMAIN_WEIGHTS, [1.08, 0.97, 0.96, 0.95, 0.99])
    assert sum(pi_b0) == pytest.approx(1.0, abs=1e-12)
    assert min(pi_b0) >= 0.10 - 1e-12
    assert pi_b0[0] > OMEGA_DOMAIN_WEIGHTS[0] + 0.10


# ---------------------------------------------------------------------------
# 2. Token Embedding IQ3_S & 418-Matrix KKT GCD-DP Solver
# ---------------------------------------------------------------------------


def test_quantize_token_embd_iq3_s_roundtrip() -> None:
    gen = torch.Generator().manual_seed(101)
    w_bf16 = (torch.randn(96, 512, generator=gen) * 0.04).to(torch.bfloat16)
    raw_bytes, w_deq_bf16 = quantize_token_embd_iq3_s(w_bf16, row_chunk=32)
    assert isinstance(raw_bytes, bytes)
    assert len(raw_bytes) == (96 * 512 // 256) * 110
    assert w_deq_bf16.dtype == torch.bfloat16
    assert w_deq_bf16.shape == (96, 512)
    re_deq = dequantize_blocks_torch(
        np.frombuffer(raw_bytes, dtype=np.uint8).copy(), TYPE_IQ3_S, device=w_bf16.device, out_dtype=torch.bfloat16
    ).reshape(96, 512)
    assert torch.equal(w_deq_bf16, re_deq)
    rel_err = (w_deq_bf16.float() - w_bf16.float()).norm() / w_bf16.float().norm()
    assert float(rel_err.item()) < 0.22


def test_solve_glimmer_v4_kkt_dp_418_matrices_and_constraints() -> None:
    plan = solve_glimmer_v4_kkt_dp(cap_bytes=E25_EXACT_CAP_BYTES)
    assert len(plan) == 418
    total_b = compute_glimmer_v4_plan_bytes(plan)
    assert total_b <= E25_EXACT_CAP_BYTES
    assert total_b >= E25_EXACT_CAP_BYTES - 262_144  # > 99.997% budget utilization!
    assert TYPE_Q2_K not in plan.values()
    assert plan["token_embd.weight"] == TYPE_IQ3_S
    assert plan["output.weight"] == TYPE_IQ3_S

    ge_q4k = {TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0}
    for il in range(V4_N_LAYER):
        p = f"blk.{il}"
        if il in (3, 7):
            assert plan[f"{p}.attn_k.weight"] == TYPE_Q8_0
            assert plan[f"{p}.attn_v.weight"] == TYPE_Q8_0
        else:
            assert plan[f"{p}.attn_k.weight"] in ge_q4k
            assert plan[f"{p}.attn_v.weight"] in ge_q4k
        if is_global_nope(il):
            assert plan[f"{p}.attn_q.weight"] in ge_q4k

    # Verify sensitivity response & per-layer d_ff_override (P19 17920 frees bytes for higher bitrates)
    dff_p19 = {il: (V4_D_FF_P19 if il >= 8 else V4_D_FF) for il in range(V4_N_LAYER)}
    sens = {"blk.12.attn_output.weight": 25.0}
    plan_p19 = solve_glimmer_v4_kkt_dp(
        cap_bytes=E25_EXACT_CAP_BYTES, layer_sensitivities=sens, d_ff_override=dff_p19
    )
    b_p19 = compute_glimmer_v4_plan_bytes(plan_p19, d_ff_override=dff_p19)
    assert b_p19 <= E25_EXACT_CAP_BYTES
    assert BLOCK_SPECS_ALL[plan_p19["blk.12.attn_output.weight"]][1] > BLOCK_SPECS_ALL[plan["blk.12.attn_output.weight"]][1]


# ---------------------------------------------------------------------------
# 3. T25g P18 Centered-Sub32 W_O (GQA Invariance + Frozen-R + 3-Way Tournament)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("qid", [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S])
def test_quantize_wo_p18_centered_sub32_frozen_r_and_tournament(qid: int) -> None:
    gen = torch.Generator().manual_seed(2027 + qid)
    n_head, n_head_kv, head_dim = 4, 2, 128
    d_in, d_out, d_o = 256, 128, n_head * head_dim

    wq = torch.randn(d_o, d_in, generator=gen) * 0.04
    wk = torch.randn(n_head_kv * head_dim, d_in, generator=gen) * 0.04
    wv = torch.randn(n_head_kv * head_dim, d_in, generator=gen) * 0.04
    wgate = torch.randn(d_o, d_in, generator=gen) * 0.04
    wo = torch.randn(d_out, d_o, generator=gen) * 0.05
    post_norm = torch.ones(d_out)

    # Build multi-domain activations with strong attention-sink DC channels & R-S correlation
    n_seqs, t_len = 10, 24
    guard_doms = [i % 5 for i in range(n_seqs)]
    sink_dims_per_head = [5, 19, 41, 77, 103, 121]
    lat = torch.randn(n_seqs, t_len, n_head, 6, generator=gen) * 0.4 + 3.8  # high-SNR positive DC sinks!
    noise = torch.randn(n_seqs, t_len, n_head, head_dim, generator=gen) * 0.55
    for idx_s, c_s in enumerate(sink_dims_per_head):
        noise[:, :, :, c_s] = lat[:, :, :, idx_s]
        # Correlate body channels with sinks so Pi_RS transfers meaningful Schur residual!
        noise[:, :, :, (c_s + 13) % head_dim] += 0.65 * (lat[:, :, :, idx_s] - 3.8)
    X_all = noise.reshape(n_seqs * t_len, d_o)
    H_o_raw = (X_all.T @ X_all) / float(X_all.shape[0])
    mu_o = X_all.mean(dim=0)
    Sigma_o_raw = derive_centered_sigma_psd(H_o_raw, mu_o)
    pre_o_val = [noise[i].reshape(t_len, d_o) for i in range(n_seqs)]

    gauge, wq_g, wk_g, wv_g, wg_g, wo_g, raw_wo, q_wo, diag = quantize_wo_p18_centered_sub32(
        wq, wk, wv, wgate, wo,
        H_o_raw, mu_o, Sigma_o_raw,
        pre_o_val, guard_doms, qid,
        post_attn_norm=post_norm,
        n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        domain_tol=1.05, p999_tol=1.15, l_max_tol=1.15,
    )

    assert diag["delta_r_bit_frozen"] is True
    assert 0.40 - 1e-6 <= diag["s_S_star_min"] <= diag["s_S_star_max"] <= 1.33 + 1e-6
    assert diag["selected"] in ("v4_p18", "snr_subblock32", "default_wo_rms")

    # Verify exact dequantize_blocks_torch roundtrip
    q_deq = dequantize_blocks_torch(raw_wo, qid, device=wo.device, out_dtype=torch.float32).reshape(d_out, d_o)
    assert float((q_deq - q_wo.float()).abs().max().item()) <= 1e-5

    # Verify exact GQA pre-quantization Wreath-Monomial forward invariance (even when s_S_star in [0.40, 1.33])
    x_tok = torch.randn(2, 8, d_in, generator=gen)
    qn_w, kn_w = torch.ones(head_dim), torch.ones(head_dim)

    def _gqa_fwd(q_m: torch.Tensor, k_m: torch.Tensor, v_m: torch.Tensor, g_m: torch.Tensor, o_m: torch.Tensor) -> torch.Tensor:
        q = _rms_norm(F.linear(x_tok, q_m).view(2, 8, n_head, head_dim), qn_w, 1e-5).transpose(1, 2)
        k = _rms_norm(F.linear(x_tok, k_m).view(2, 8, n_head_kv, head_dim), kn_w, 1e-5).transpose(1, 2)
        v = F.linear(x_tok, v_m).view(2, 8, n_head_kv, head_dim).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(2, 8, d_o)
        return F.linear(ao * torch.sigmoid(F.linear(x_tok, g_m)), o_m)

    y_orig = _gqa_fwd(wq, wk, wv, wgate, wo)
    y_gauged = _gqa_fwd(wq_g, wk_g, wv_g, wg_g, wo_g)
    assert float((y_orig - y_gauged).abs().max().item()) < 1e-5

    # Directly verify _polish_wo_sink_subblocks_frozen_r freezes superblock d AND every body R column to 0.0!
    pc_eye = prepare_ldlq_cholesky(torch.eye(d_o), bsz=256, damp_frac=0.01, shrinkage_eta=0.0)
    raw_init, _ = _quantize_matrix_omega(wo, torch.eye(d_o), qid, shrinkage_eta=0.0, cdq_passes=1, precomp=pc_eye)
    q_init = dequantize_blocks_torch(raw_init, qid, device=wo.device, out_dtype=torch.float32).reshape(d_out, d_o)
    d_before = unpack_super_d(raw_init.reshape(-1, BLOCK_SPECS_ALL[qid][1]), qid).copy()

    sb_mask = torch.zeros((n_head, head_dim), dtype=torch.bool)
    sb_mask[:, :32] = True
    sink_idx = sb_mask.reshape(d_o).nonzero(as_tuple=False).squeeze(-1)
    rest_idx = (~sb_mask.reshape(d_o)).nonzero(as_tuple=False).squeeze(-1)

    W_perturbed = q_init.clone()
    W_perturbed[:, sink_idx] += 0.08 * torch.randn(d_out, int(sink_idx.numel()), generator=gen)
    H_sink = torch.zeros((d_o, d_o))
    H_sink[sink_idx, sink_idx] = 1.0
    raw_pol, q_pol_m = _polish_wo_sink_subblocks_frozen_r(W_perturbed, raw_init, H_sink, qid, head_dim=128, sink_width=32, n_passes=2)
    d_after = unpack_super_d(raw_pol.reshape(-1, BLOCK_SPECS_ALL[qid][1]), qid)
    q_pol = dequantize_blocks_torch(raw_pol, qid, device=wo.device, out_dtype=torch.float32).reshape(d_out, d_o)

    assert np.array_equal(d_before, d_after), "Superblock d changed during frozen-d sink polish!"
    assert torch.equal(q_pol[:, rest_idx], q_init[:, rest_idx]), "Body R subblocks drifted by >= 1 bit!"
    assert float((q_pol - q_pol_m).abs().max().item()) <= 1e-5
    loss_before = float((q_init[:, sink_idx] - W_perturbed[:, sink_idx]).square().sum().item())
    loss_after = float((q_pol[:, sink_idx] - W_perturbed[:, sink_idx]).square().sum().item())
    assert loss_after < loss_before


# ---------------------------------------------------------------------------
# 4. P19 Physical 256-Aligned FFN Slice, GGUF Assembler & End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_glimmer_gguf(
    path: Path,
    *,
    n_layer: int = 4,
    d_model: int = 256,
    d_ff: int = 768,
    vocab: int = 64,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int = 128,
    quantized: bool = False,
    seed: int = 77,
    weights_in: Dict[str, torch.Tensor] | None = None,
) -> Dict[str, torch.Tensor]:
    """Write a 100% valid GGUF v3 Muse-Glimmer model (either BF16 teacher or quantized base_gguf)."""
    gen = torch.Generator().manual_seed(seed)
    d_o = n_head * head_dim
    d_kv = n_head_kv * head_dim
    weights: Dict[str, torch.Tensor] = {}

    def _get_w(nm: str, shape: Tuple[int, ...], is_norm: bool = False) -> torch.Tensor:
        if weights_in is not None and nm in weights_in:
            t = weights_in[nm]
        elif is_norm:
            t = torch.ones(shape, dtype=torch.float32)
        else:
            t = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        weights[nm] = t
        return t

    tensor_specs: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    H_eye_m = torch.eye(d_model, dtype=torch.float32)
    H_eye_o = torch.eye(d_o, dtype=torch.float32)
    H_eye_ff = torch.eye(d_ff, dtype=torch.float32)

    def _emit_mat(nm: str, out_f: int, in_f: int, qid_if_q: int, H_eye: torch.Tensor) -> None:
        w = _get_w(nm, (out_f, in_f), is_norm=False)
        dims_gguf = (in_f, out_f)
        if not quantized:
            raw = w.to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(-1).tobytes()
            tensor_specs.append((nm, dims_gguf, TYPE_BF16, raw))
        elif qid_if_q == TYPE_Q3_K:
            from nagi_quant.gguf_codecs import pack_q3_k
            wf = w.float().numpy().reshape(-1, 16, 16)
            nb = wf.shape[0]
            d_q3 = np.full((nb,), 0.005, dtype=np.float32)
            sc_q3 = np.full((nb, 16), 8, dtype=np.int8)
            q_q3 = np.clip(np.rint(wf / 0.04), -4, 3).astype(np.int8)
            raw_q3k = pack_q3_k(d_q3, sc_q3, q_q3)
            tensor_specs.append((nm, dims_gguf, TYPE_Q3_K, np.ascontiguousarray(raw_q3k, dtype=np.uint8).tobytes()))
        else:
            raw_np, _ = _quantize_matrix_omega(w, H_eye, qid_if_q, shrinkage_eta=0.0, cdq_passes=1)
            tensor_specs.append((nm, dims_gguf, qid_if_q, np.ascontiguousarray(raw_np, dtype=np.uint8).tobytes()))

    def _emit_norm(nm: str, dim: int) -> None:
        w = _get_w(nm, (dim,), is_norm=True)
        tensor_specs.append((nm, (dim,), TYPE_F32, w.float().numpy().astype(np.float32).tobytes()))

    _emit_mat("token_embd.weight", vocab, d_model, TYPE_Q3_K, H_eye_m)
    _emit_mat("output.weight", vocab, d_model, TYPE_IQ3_S, H_eye_m)
    _emit_norm("output_norm.weight", d_model)

    for il in range(n_layer):
        p = f"blk.{il}"
        kv_q = TYPE_Q8_0 if il == 3 else TYPE_Q4_K
        qq = TYPE_Q4_K if is_global_nope(il) else TYPE_IQ2_S
        _emit_mat(f"{p}.attn_q.weight", d_o, d_model, qq, H_eye_m)
        _emit_mat(f"{p}.attn_k.weight", d_kv, d_model, kv_q, H_eye_m)
        _emit_mat(f"{p}.attn_v.weight", d_kv, d_model, kv_q, H_eye_m)
        _emit_mat(f"{p}.attn_gate.weight", d_o, d_model, TYPE_IQ2_XXS, H_eye_m)
        _emit_mat(f"{p}.attn_output.weight", d_model, d_o, TYPE_IQ2_XXS, H_eye_o)
        _emit_mat(f"{p}.ffn_gate.weight", d_ff, d_model, TYPE_IQ2_XXS, H_eye_m)
        _emit_mat(f"{p}.ffn_up.weight", d_ff, d_model, TYPE_IQ2_XXS, H_eye_m)
        _emit_mat(f"{p}.ffn_down.weight", d_model, d_ff, TYPE_IQ2_XXS, H_eye_ff)
        for ns, ndim in (
            ("attn_norm.weight", d_model),
            ("post_attention_norm.weight", d_model),
            ("ffn_norm.weight", d_model),
            ("post_ffw_norm.weight", d_model),
            ("attn_q_norm.weight", head_dim),
            ("attn_k_norm.weight", head_dim),
        ):
            _emit_norm(f"{p}.{ns}", ndim)

    kvs: List[bytes] = [
        _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("muse-glimmer"),
        _pack_gguf_str("general.alignment") + struct.pack("<II", 4, 32),
        _pack_gguf_str("general.file_type") + struct.pack("<II", 4, 19 if quantized else 32),
        _pack_gguf_str("muse-glimmer.block_count") + struct.pack("<II", 4, n_layer),
        _pack_gguf_str("muse-glimmer.embedding_length") + struct.pack("<II", 4, d_model),
        _pack_gguf_str("muse-glimmer.feed_forward_length") + struct.pack("<II", 4, d_ff),
        _pack_gguf_str("muse-glimmer.attention.head_count") + struct.pack("<II", 4, n_head),
        _pack_gguf_str("muse-glimmer.attention.head_count_kv") + struct.pack("<II", 4, n_head_kv),
        _pack_gguf_str("muse-glimmer.attention.key_length") + struct.pack("<II", 4, head_dim),
        _pack_gguf_str("muse-glimmer.attention.sliding_window") + struct.pack("<II", 4, 32),
        _pack_gguf_str("muse-glimmer.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1e-5),
        _pack_gguf_str("muse-glimmer.logit_scale") + struct.pack("<If", 6, 0.19611613),
        _pack_gguf_str("muse-glimmer.final_logit_softcapping") + struct.pack("<If", 6, 20.0),
        _pack_gguf_str("muse-glimmer.rope.freq_base") + struct.pack("<If", 6, 500000.0),
    ]

    align = 32
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensor_specs), len(kvs)))
        for kb in kvs:
            f.write(kb)
        roff = 0
        offsets: List[int] = []
        for nm, dims, qid, payload in tensor_specs:
            f.write(_pack_gguf_str(nm))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", qid, roff))
            offsets.append(roff)
            roff = ((roff + len(payload) + align - 1) // align) * align
        pos = f.tell()
        dstart = ((pos + align - 1) // align) * align
        if dstart > pos:
            f.write(b"\x00" * (dstart - pos))
        for (_, _, _, payload), off in zip(tensor_specs, offsets):
            target = dstart + off
            if target > f.tell():
                f.write(b"\x00" * (target - f.tell()))
            f.write(payload)
    return weights


def test_compile_ffn_p19_pruned_iso_byte_upgrade_and_compensation() -> None:
    gen = torch.Generator().manual_seed(314)
    d_model, d_ff, prune_k = 256, 768, 256
    fg = torch.randn(d_ff, d_model, generator=gen) * 0.04
    fu = torch.randn(d_ff, d_model, generator=gen) * 0.04
    fd = torch.randn(d_model, d_ff, generator=gen) * 0.05
    H_in = torch.eye(d_model)
    raw_fg, q_fg = _quantize_matrix_omega(fg, H_in, TYPE_IQ2_XXS, shrinkage_eta=0.0, cdq_passes=1)
    raw_fu, q_fu = _quantize_matrix_omega(fu, H_in, TYPE_IQ2_XXS, shrinkage_eta=0.0, cdq_passes=1)

    # Synthetic FFN activations with 256 low-variance/high-DC prunable channels + kept DC sinks + correlation
    X = torch.randn(512, d_ff, generator=gen) * 0.8
    X[:, :24] = torch.randn(512, 24, generator=gen) * 0.15 + 3.0  # strong kept DC sinks
    X[:, 512:] = 0.45 * (X[:, 256:512] - X[:, 256:512].mean(0)) + 0.03 * torch.randn(512, 256, generator=gen) + 0.8
    H_ff_raw = (X.T @ X) / float(X.shape[0])
    mu_ff = X.mean(dim=0)
    Sigma_ff = derive_centered_sigma_psd(H_ff_raw, mu_ff)

    res = compile_ffn_p19_pruned(
        raw_fg, q_fg, TYPE_IQ2_XXS,
        raw_fu, q_fu, TYPE_IQ2_XXS,
        fd, H_ff_raw, mu_ff, Sigma_ff, TYPE_IQ2_XXS,
        prune_k=prune_k, n_fit_tokens=512,
    )
    assert res["d_ff_kept"] == 512
    assert res["new_ffn_bytes"] <= res["orig_ffn_bytes"]
    assert BLOCK_SPECS_ALL[res["qid_fd"]][1] > BLOCK_SPECS_ALL[TYPE_IQ2_XXS][1]  # Iso-byte codec upgrade!
    assert res["alpha_sink"] > 1.0
    assert res["shapes_gguf"] == {"ffn_gate": (256, 512), "ffn_up": (256, 512), "ffn_down": (512, 256)}

    # Row-sliced Q_gate bytes must dequantize identically to Q_gate tensor
    fg_deq = dequantize_blocks_torch(res["raw_fg"], TYPE_IQ2_XXS, device=fg.device, out_dtype=torch.float32).reshape(512, 256)
    assert float((fg_deq - res["Q_gate"].float()).abs().max().item()) <= 1e-6

    # Top-4 Schur + Sherman-Morrison target must have strictly lower MSE than uncompensated slice
    X_val = torch.randn(256, d_ff, generator=gen) * 0.8
    X_val[:, :24] = torch.randn(256, 24, generator=gen) * 0.15 + 3.0
    X_val[:, 512:] = 0.45 * (X_val[:, 256:512] - X_val[:, 256:512].mean(0)) + 0.03 * torch.randn(256, 256, generator=gen) + 0.8
    y_true = X_val @ fd.T
    kept_idx = res["kept_idx"]
    y_naive = X_val[:, kept_idx] @ fd[:, kept_idx].T
    y_p19_target = X_val[:, kept_idx] @ res["W_down_kept_target"].T
    assert float((y_p19_target - y_true).square().mean().item()) < 0.5 * float((y_naive - y_true).square().mean().item())


def test_assemble_glimmer_v4_gguf_and_end_to_end_canary_and_full(tmp_path: Path) -> None:
    bf16_gguf = tmp_path / "bf16.gguf"
    base_gguf = tmp_path / "e25_base.gguf"
    weights = _write_synthetic_glimmer_gguf(bf16_gguf, quantized=False)
    _write_synthetic_glimmer_gguf(base_gguf, quantized=True, weights_in=weights)

    # 1. Test assemble_glimmer_v4_gguf with mixed per-layer ffn_lengths ARRAY + shape_overrides
    sliced_gguf = tmp_path / "sliced_array.gguf"
    raw_512 = np.zeros((512 * 256 // 256) * 66, dtype=np.uint8).tobytes()
    assemble_glimmer_v4_gguf(
        base_gguf,
        sliced_gguf,
        overrides={
            "blk.1.ffn_gate.weight": (TYPE_IQ2_XXS, raw_512),
            "blk.1.ffn_up.weight": (TYPE_IQ2_XXS, raw_512),
            "blk.1.ffn_down.weight": (TYPE_IQ2_XXS, raw_512),
        },
        shape_overrides={
            "blk.1.ffn_gate.weight": (256, 512),
            "blk.1.ffn_up.weight": (256, 512),
            "blk.1.ffn_down.weight": (512, 256),
        },
        ffn_lengths=[768, 512, 768, 768],
    )
    kv_arr, tidx_arr = read_gguf_index(sliced_gguf)
    assert kv_arr["muse-glimmer.feed_forward_length"] == [768, 512, 768, 768]
    assert tidx_arr["blk.1.ffn_gate.weight"].dims_gguf == (256, 512)
    assert tidx_arr["blk.1.ffn_down.weight"].dims_gguf == (512, 256)
    assert tidx_arr["blk.0.ffn_down.weight"].dims_gguf == (768, 256)

    # 2. Build zero-leak synthetic prep_pt (5 domains) and run BOTH canary subset & full compile
    rng = np.random.default_rng(99)
    cal_seqs = [rng.integers(0, 64, size=12).tolist() for _ in range(15)]
    cal_doms = [i % 5 for i in range(15)]
    guard_seqs = [rng.integers(0, 64, size=10).tolist() for _ in range(10)]
    guard_doms = [i % 5 for i in range(10)]
    prep_pt = tmp_path / "prep_v4.pt"
    torch.save(
        {
            "zero_leak_verified": True,
            "cal_seqs": cal_seqs,
            "cal_domain_ids": cal_doms,
            "guard_seqs": guard_seqs,
            "guard_domain_ids": guard_doms,
            "token_margin_weights": torch.ones(15 * 12, dtype=torch.float32),
        },
        prep_pt,
    )

    # 2a. Canary subset compilation (layers_subset=(0, 3)): untouched layers 1, 2 & output.weight stay base_gguf!
    canary_gguf = tmp_path / "canary_v4.gguf"
    canary_npz = tmp_path / "canary_sketch.npz"
    res_canary = run_glimmer_v4_compile(
        bf16_gguf,
        base_gguf,
        prep_pt,
        canary_gguf,
        layers_subset=(0, 3),
        enable_p19=False,
        sketch_npz_out=canary_npz,
        cal_limit_per_domain=1,
    )
    assert res_canary["compiled_layers"] == [0, 3]
    assert canary_gguf.exists() and canary_npz.exists()
    with np.load(canary_npz, allow_pickle=False) as z:
        assert "L00__attn_ov_mse" in z and "L03__ffn_ov_mse" in z
        meta = json.loads(bytes(z["__manifest_utf8__"]).decode("utf-8"))
        assert isinstance(meta, dict)

    _, base_tidx = read_gguf_index(base_gguf)
    _, can_tidx = read_gguf_index(canary_gguf)
    assert can_tidx["token_embd.weight"].qtype_id == TYPE_IQ3_S
    with open(base_gguf, "rb") as fb, open(canary_gguf, "rb") as fc:
        # Untouched layer 2 must match base_gguf byte-for-byte!
        raw_b_l2 = read_tensor_raw(fb, base_tidx["blk.2.ffn_down.weight"])
        raw_c_l2 = read_tensor_raw(fc, can_tidx["blk.2.ffn_down.weight"])
        assert np.array_equal(raw_b_l2, raw_c_l2)

    # 2b. Full 4-layer compilation (layers_subset=None, enable_p19=True)
    full_gguf = tmp_path / "full_v4.gguf"
    full_npz = tmp_path / "full_sketch.npz"
    res_full = run_glimmer_v4_compile(
        bf16_gguf,
        base_gguf,
        prep_pt,
        full_gguf,
        layers_subset=None,
        enable_p19=True,
        sketch_npz_out=full_npz,
        cal_limit_per_domain=1,
        cap_bytes=int(base_gguf.stat().st_size) + 2_000_000,
        prune_k_p19=256,
    )
    assert res_full["is_full_compile"] is True
    assert res_full["compiled_layers"] == [0, 1, 2, 3]
    _, full_tidx = read_gguf_index(full_gguf)
    assert full_tidx["token_embd.weight"].qtype_id == TYPE_IQ3_S
    assert full_tidx["output.weight"].qtype_id == TYPE_IQ3_S
    with np.load(full_npz, allow_pickle=False) as zf:
        assert "lm_head__cand_kl" in zf
