"""Unit tests for Nagi-v2-SOTA (E22) Stage 0/2/3A/3B mechanics (Pillar XVII T17a-T17d)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nagi_quant.e20_core import (
    MAX_GGUF_BYTES,
    MAX_GGUF_BYTES_V2,
    check_e20_kill_gates,
    e20_loss_and_metrics,
    extract_think_mask_from_gguf_ids,
    load_and_merge_e20_datasets,
)
from nagi_quant.e20_pipeline import evaluate_e21_ood_hard_gate
from nagi_quant.e22_v2 import (
    _extract_harmony_final_channel,
    _extract_mbpp_train_spec,
    compute_grpo_token_ppo_loss,
    compute_rloo_advantages,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_XXS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
)
from nagi_quant.run_apex import (
    _permute_ggml_rows_inplace,
    _scale_ggml_row_scales_inplace,
    plan_e22_v2_sota_zerodonor_qtypes,
    plan_e22_v2_tight_zerodonor_qtypes,
)


def _make_random_ggml_raw(qtype_id: int, out_f: int, in_f: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    n_blk = (out_f * in_f) // bsz
    blocks = rng.integers(0, 256, size=(n_blk, bbytes), dtype=np.uint8)
    # Put realistic 30B super-scales (~5e-5..5e-4) at byte offset 0..2 (and 2..4 for Q4_K/Q5_K)
    d_vals = rng.uniform(8e-5, 4e-4, size=(n_blk, 1)).astype(np.float16)
    blocks[:, 0:2] = d_vals.view(np.uint8)
    if qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
        dm_vals = rng.uniform(5e-5, 2e-4, size=(n_blk, 1)).astype(np.float16)
        blocks[:, 2:4] = dm_vals.view(np.uint8)
    # Set row 0 block 0 super-scale strictly to 0.0 to test exact zero preservation
    z16 = np.array([0.0], dtype=np.float16).view(np.uint8)
    blocks[0, 0:2] = z16
    if qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
        blocks[0, 2:4] = z16
    return blocks.reshape(-1)


@pytest.mark.parametrize("qtype_id", [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_Q4_K, TYPE_Q5_K])
def test_scale_ggml_row_scales_fp16_clamp_and_zero_preserve(qtype_id: int) -> None:
    out_f, in_f = 4, 256
    raw = _make_random_ggml_raw(qtype_id, out_f, in_f, seed=qtype_id)
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    d_orig = np.ascontiguousarray(raw.reshape(out_f, bbytes)[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    # Row 0: zero scale stays zero; Row 1: extreme underflow -> smallest_subnormal; Row 2: overflow -> 65504; Row 3: real 0.5x on ~1e-4 scale preserved!
    mult = np.array([10.0, 1e-12, 1e10, 0.5], dtype=np.float32)
    scaled = _scale_ggml_row_scales_inplace(raw, qtype_id, out_f, in_f, mult)
    sb = scaled.reshape(out_f, bbytes)
    d_out = np.ascontiguousarray(sb[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    assert d_out[0] == 0.0, "Zero super-scale must stay strictly 0.0"
    assert abs(d_out[1] - float(np.finfo(np.float16).smallest_subnormal)) < 1e-8, f"Underflow clamp failed: {d_out[1]}"
    assert abs(d_out[2] - 65504.0) < 1e-1, f"Overflow clamp failed: {d_out[2]}"
    # Crucial P0-4 regression guard: realistic ~1e-4 scale multiplied by 0.5 must NOT be clamped up to 2^-12!
    assert abs(d_out[3] - 0.5 * d_orig[3]) / max(0.5 * d_orig[3], 1e-9) < 0.02, f"Real 30B scale corrupted: {d_orig[3]} * 0.5 -> {d_out[3]}"
    assert np.isfinite(d_out).all()


@pytest.mark.parametrize("qtype_id", [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_Q4_K])
def test_permute_ggml_rows_bit_exact_lossless(qtype_id: int) -> None:
    out_f, in_f = 8, 512
    raw = _make_random_ggml_raw(qtype_id, out_f, in_f, seed=100 + qtype_id)
    perm = np.array([5, 0, 7, 2, 1, 6, 3, 4], dtype=np.int64)
    perm_raw = _permute_ggml_rows_inplace(raw, qtype_id, out_f, in_f, perm)
    w_orig = dequantize_blocks_torch(raw, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32).reshape(out_f, in_f)
    w_perm = dequantize_blocks_torch(perm_raw, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32).reshape(out_f, in_f)
    assert torch.equal(w_perm, w_orig[perm]), f"Row permutation not bit-exact for qtype={qtype_id}"


def test_swiglu_monomial_gauge_exact_invariance() -> None:
    torch.manual_seed(7)
    d_in, d_ff, d_out = 256, 8, 16
    fg_raw = _make_random_ggml_raw(TYPE_IQ3_XXS, d_ff, d_in, seed=11)
    fu_raw = _make_random_ggml_raw(TYPE_IQ3_XXS, d_ff, d_in, seed=12)
    fg = dequantize_blocks_torch(fg_raw, TYPE_IQ3_XXS, device=torch.device("cpu"), out_dtype=torch.float32).reshape(d_ff, d_in)
    fu = dequantize_blocks_torch(fu_raw, TYPE_IQ3_XXS, device=torch.device("cpu"), out_dtype=torch.float32).reshape(d_ff, d_in)
    fd = torch.randn(d_out, d_ff)
    x = torch.randn(2, 4, d_in)

    s_d = torch.tensor([0.5, 1.0, 2.0, 0.5, 2.0, 1.0, 0.5, 2.0], dtype=torch.float32)  # exact powers of 2 -> exact FP16!
    perm = np.array([3, 7, 1, 5, 0, 6, 2, 4], dtype=np.int64)
    fg_p_raw = _permute_ggml_rows_inplace(fg_raw, TYPE_IQ3_XXS, d_ff, d_in, perm)
    fu_s_raw = _scale_ggml_row_scales_inplace(fu_raw, TYPE_IQ3_XXS, d_ff, d_in, (1.0 / s_d).numpy())
    fu_p_raw = _permute_ggml_rows_inplace(fu_s_raw, TYPE_IQ3_XXS, d_ff, d_in, perm)
    fg_p = dequantize_blocks_torch(fg_p_raw, TYPE_IQ3_XXS, device=torch.device("cpu"), out_dtype=torch.float32).reshape(d_ff, d_in)
    fu_p = dequantize_blocks_torch(fu_p_raw, TYPE_IQ3_XXS, device=torch.device("cpu"), out_dtype=torch.float32).reshape(d_ff, d_in)
    fd_p = fd[:, perm] * s_d[perm].unsqueeze(0)

    y_base = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, fg)) * torch.nn.functional.linear(x, fu), fd)
    y_gauge = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, fg_p)) * torch.nn.functional.linear(x, fu_p), fd_p)
    assert torch.allclose(y_base, y_gauge, atol=1e-4, rtol=1e-4), f"Max diff={float((y_base - y_gauge).abs().max())}"


def _build_synthetic_glimmer_tidx() -> dict:
    tidx = {}
    # Exact Muse-Glimmer-1.5-30B geometry: d_model=6656, n_head=32, n_head_kv=2, head_dim=128 -> d_q=4096, d_kv=256
    d_model, d_q, d_kv, d_ff = 6656, 4096, 256, 19968
    # Exact Unsloth UD-IQ2_XXS KV layout: L0..3 IQ2_S (8 KV), 24 mid layers IQ3_XXS (48 KV), rest Q4_K
    iq3xxs_kv_layers = set(range(4, 28))
    for il in range(52):
        p = f"blk.{il}"
        if il <= 3:
            kv_qid = TYPE_IQ2_S
        elif il in iq3xxs_kv_layers:
            kv_qid = TYPE_IQ3_XXS
        else:
            kv_qid = TYPE_Q4_K
        q_qid = TYPE_IQ2_S if il <= 3 else TYPE_Q4_K
        gate_qid = TYPE_IQ2_XXS if il == 23 else TYPE_IQ2_XS
        specs = [
            (f"{p}.attn_q.weight", q_qid, d_q * d_model),
            (f"{p}.attn_k.weight", kv_qid, d_kv * d_model),
            (f"{p}.attn_v.weight", kv_qid, d_kv * d_model),
            (f"{p}.attn_gate.weight", gate_qid, d_q * d_model),
            (f"{p}.attn_output.weight", TYPE_IQ2_XS, d_model * d_q),
            (f"{p}.ffn_gate.weight", TYPE_IQ2_XXS, d_ff * d_model),
            (f"{p}.ffn_up.weight", TYPE_IQ2_XXS, d_ff * d_model),
            (f"{p}.ffn_down.weight", TYPE_IQ2_S if il <= 2 else TYPE_IQ2_XXS, d_model * d_ff),
        ]
        for nm, qid, nel in specs:
            bsz, bbytes = BLOCK_SPECS_ALL[qid]
            tidx[nm] = SimpleNamespace(qtype_id=qid, n_elements=nel, n_bytes=(nel // bsz) * bbytes)
    return tidx


def test_e22_zerodonor_plans_exact_bytes_and_zero_donors() -> None:
    tidx = _build_synthetic_glimmer_tidx()
    base_bytes = 10_740_580_128  # Exact Unsloth UD-IQ2_XXS bytes
    plan_tight, info_tight = plan_e22_v2_tight_zerodonor_qtypes(tidx, base_gguf_bytes=base_bytes)
    assert info_tight["n_donors"] == 0
    assert info_tight["projected_total_bytes"] <= MAX_GGUF_BYTES_V2

    plan_sota, info_sota = plan_e22_v2_sota_zerodonor_qtypes(tidx, base_gguf_bytes=base_bytes)
    assert info_sota["n_donors"] == 0
    assert info_sota["projected_total_bytes"] == 10_774_552_352, f"Got {info_sota['projected_total_bytes']}"
    assert plan_sota["blk.3.attn_k.weight"] == TYPE_Q8_0
    assert plan_sota["blk.3.attn_v.weight"] == TYPE_Q8_0
    assert plan_sota["blk.7.attn_k.weight"] == TYPE_Q8_0
    assert plan_sota["blk.7.attn_v.weight"] == TYPE_Q8_0
    assert plan_sota["blk.3.attn_q.weight"] == TYPE_Q4_K
    assert plan_sota["blk.23.attn_gate.weight"] == TYPE_IQ2_XS
    assert info_sota["projected_total_bytes"] <= MAX_GGUF_BYTES_V2
    for il in range(52):
        if il not in (3, 7):
            assert plan_sota[f"blk.{il}.attn_k.weight"] == TYPE_Q4_K
            assert plan_sota[f"blk.{il}.attn_v.weight"] == TYPE_Q4_K


def test_think_mask_and_t17c_stopping_hazard_loss_direction() -> None:
    # Harmony sequence: [user(10), 11, <|channel|>(200), analysis(201), 30, 31, <|end|>(202), <|channel|>(200), final(203), 40, <|return|>(204)]
    ids = torch.tensor([[10, 11, 200, 201, 30, 31, 202, 200, 203, 40, 204]], dtype=torch.long)
    tm = extract_think_mask_from_gguf_ids(
        ids,
        channel_id=200,
        analysis_ids=[201],
        final_ids=[203],
        exit_ids=[200, 202, 204],
    )
    # t=3 is cur=201 (skipped: right after channel_id), t=4 predicts 31, t=5 predicts 202 (exit!) -> both True, rest False!
    expected = torch.tensor([[False, False, False, False, True, True, False, False, False, False]])
    assert torch.equal(tm, expected), f"Got {tm.tolist()} != {expected.tolist()}"

    # Test T17c gradients on exit logits: under-exit pushes exit logits UP, over-exit pushes DOWN!
    vocab = 32
    exit_ids = [28, 29]
    b, t_len, k = 1, 6, 4
    top_idx = torch.arange(k).view(1, 1, k).expand(b, t_len, k).clone()
    top_prob = torch.full((b, t_len, k), 0.22)
    tail_prob = torch.full((b, t_len), 0.12)
    think_m = torch.tensor([[False, True, True, True, True, False]])
    h_star = torch.tensor([[0.01, 0.02, 0.05, 0.15, 0.60, 0.01]])

    # Exact match -> zero hazard loss
    z_match = torch.zeros(b, t_len, vocab)
    for ti in range(t_len):
        p_ex = float(h_star[0, ti]) / 2.0
        p_rest = (1.0 - float(h_star[0, ti])) / (vocab - 2)
        z_match[0, ti, :] = math.log(p_rest)
        z_match[0, ti, exit_ids] = math.log(p_ex)
    _, m0 = e20_loss_and_metrics(
        z_match, top_idx, top_prob, tail_prob,
        exit_token_ids=exit_ids, teacher_exit_prob=h_star, think_mask=think_m,
        lambda_haz_kl=1.0, lambda_haz_lock=10.0, lambda_haz_antiloop=3.0,
    )
    assert float(m0["loss_haz_kl"]) < 1e-6
    assert float(m0["loss_haz_lock"]) < 1e-6
    assert float(m0["loss_haz_antiloop"]) < 1e-6
    assert abs(float(m0["haz_cum_ratio"]) - 1.0) < 1e-4

    # Under-exit (loop regime): exit logits too low => negative grad w.r.t. exit logits (SGD raises them!)
    z_under = z_match.clone()
    z_under[0, :, exit_ids] -= 3.0
    z_under.requires_grad_(True)
    loss_u, mu = e20_loss_and_metrics(
        z_under, top_idx, top_prob, tail_prob,
        exit_token_ids=exit_ids, teacher_exit_prob=h_star, think_mask=think_m,
        lambda_haz_kl=1.0, lambda_haz_lock=10.0, lambda_haz_antiloop=3.0, lambda_fork_ent=1.0,
    )
    loss_u.backward()
    # Extreme under-exit (h_q < 1e-10): log-space T17c must STILL have non-zero upward gradient (no dead zone!)
    z_tiny = z_match.clone()
    z_tiny[0, :, exit_ids] -= 25.0
    z_tiny.requires_grad_(True)
    loss_t, _ = e20_loss_and_metrics(
        z_tiny, top_idx, top_prob, tail_prob,
        exit_token_ids=exit_ids, teacher_exit_prob=h_star, think_mask=think_m,
        lambda_haz_kl=1.0, lambda_haz_lock=0.0, lambda_haz_antiloop=0.0,
    )
    loss_t.backward()
    assert torch.isfinite(z_tiny.grad).all()
    assert float(z_tiny.grad[0, 4, exit_ids].mean()) < -1e-4, "Log-space T17c must have non-zero grad even at h_q < 1e-10!"


def test_mbpp_train_spec_and_harmony_final_channel_extract() -> None:
    # Rejects test-split IDs (<= 510), accepts train/val IDs (> 510) with prompt + sig_block
    test_row = {
        "task_id": 150,
        "prompt": "Write a python function to add two numbers and return the exact integer sum.",
        "code": "def add_two(a, b):\n    return a + b\n",
        "test_list": ["assert add_two(2, 3) == 5"],
    }
    assert _extract_mbpp_train_spec(test_row) is None
    train_row = {**test_row, "task_id": 650}
    spec = _extract_mbpp_train_spec(train_row)
    assert spec is not None and "def add_two(a, b):" in spec["prompt"] and "assert add_two(2, 3) == 5" in spec["prompt"]

    raw_resp = "<|channel|>analysis<|message|>draft: ```python\ndef bad(): pass\n```<|end|><|start|>assistant<|channel|>final<|message|>```python\ndef add_two(a, b): return a + b\n```"
    fin = _extract_harmony_final_channel(raw_resp)
    assert "def add_two" in fin and "def bad" not in fin

    # Muse-Glimmer native format: <|start|>assistant to=self<|message|> ... <|eom|><|start|>assistant to=user<|message|> ... <|eot|>
    glimmer_resp = (
        "<|start|>assistant to=self<|message|>draft ```python\ndef bad(): pass\n```<|eom|>"
        "<|start|>assistant to=user<|message|>```python\ndef add_two(a, b): return a + b\n```<|eot|>"
    )
    gfin = _extract_harmony_final_channel(glimmer_resp)
    assert "def add_two" in gfin and "def bad" not in gfin and "<|eot|>" not in gfin

    # Glimmer think_mask test: [user, 10, <|start|>(200022), assistant(5), to=(6), self(7), <|message|>(200023), 30, 31, <|eom|>(200007), <|start|>(200022), assistant(5), to=(6), user(8), <|message|>(200023), 40, <|eot|>(200008)]
    g_ids = torch.tensor([[10, 200022, 5, 6, 7, 200023, 30, 31, 200007, 200022, 5, 6, 8, 200023, 40, 200008]], dtype=torch.long)
    g_tm = extract_think_mask_from_gguf_ids(
        g_ids, start_id=200022, message_id=200023, self_ids=[7], exit_ids=[200007, 200008],
    )
    # Active at t=5 (<|message|>->30), t=6 (30->31), t=7 (31-><|eom|>) only!
    exp_g = torch.tensor([[False, False, False, False, False, True, True, True, False, False, False, False, False, False, False]])
    assert torch.equal(g_tm, exp_g), f"Glimmer think_mask mismatch: {g_tm.tolist()} != {exp_g.tolist()}"


def test_load_and_merge_with_hazard_cache(tmp_path) -> None:
    prep = tmp_path / "prep"
    op = tmp_path / "op"
    lc = tmp_path / "lc"
    hz = tmp_path / "hz"
    for d in (prep, op, lc, hz):
        d.mkdir()

    def _mk_pt(n: int, seq_len: int, dom_id: int) -> dict:
        t_len = seq_len - 1
        return {
            "input_ids": torch.randint(1, 100, (n, seq_len), dtype=torch.long),
            "top_idx": torch.randint(1, 100, (n, t_len, 4), dtype=torch.int32),
            "top_prob": torch.full((n, t_len, 4), 0.2, dtype=torch.float16),
            "tail_prob": torch.full((n, t_len), 0.2, dtype=torch.float16),
            "domain_ids": torch.full((n,), dom_id, dtype=torch.long),
            "top10_logits": torch.randn(n, t_len, 4, dtype=torch.float16),
        }

    torch.save(_mk_pt(4, 16, 0), prep / "teacher_train_v3.pt")
    torch.save(_mk_pt(6, 16, 2), op / "onpolicy_targets.pt")
    torch.save(_mk_pt(2, 32, 2), lc / "longcot_train_2048.pt")
    torch.save(
        {
            "sources": {
                "prep_v3": {"teacher_exit_prob": torch.full((4, 15), 0.05), "think_mask": torch.ones((4, 15), dtype=torch.bool)},
                "onpolicy": {"teacher_exit_prob": torch.full((6, 15), 0.10), "think_mask": torch.ones((6, 15), dtype=torch.bool)},
                "longcot": {"teacher_exit_prob": torch.full((2, 31), 0.08), "think_mask": torch.ones((2, 31), dtype=torch.bool)},
            }
        },
        hz / "hazard_cache.pt",
    )

    merged = load_and_merge_e20_datasets(prep, onpolicy_dir=op, longcot_dir=lc, hazard_cache_dir=hz)
    assert merged["input_ids"].shape == (12, 32)
    assert merged["teacher_exit_prob"].shape == (12, 31)
    assert merged["think_mask"].shape == (12, 31)
    # Padded tail positions on short prep_v3/onpolicy seqs must have think_mask=False
    assert not bool(merged["think_mask"][:10, 15:].any())
    assert bool(merged["think_mask"][10:, :].all())


def test_grpo_token_ppo_loss_and_rloo_invariants() -> None:
    advs = compute_rloo_advantages([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(sum(advs)) < 1e-6, f"RLOO advantages must be zero-sum: {advs}"
    assert advs[0] > 0.0 and advs[2] < 0.0

    # Step-0 parity: logp_new == logp_old => max_ratio_dev == 0, clip_frac == 0
    logp_old = torch.tensor([[-0.5, -0.4, -0.3, -0.2], [-0.6, -0.5, -0.4, -0.3]])
    logp_new = logp_old.clone().requires_grad_(True)
    gm = torch.tensor([[True, True, True, False], [True, True, True, True]])
    adv = torch.tensor([1.0, -1.0])
    loss0, m0 = compute_grpo_token_ppo_loss(logp_new, logp_old, gm, adv, eps_clip=0.12)
    assert float(m0["max_ratio_dev"]) < 1e-6
    assert float(m0["clip_frac"]) == 0.0
    # Equal per-token ratio=1.0 -> per-seq obj = +1.0 and -1.0 -> mean 0.0!
    assert abs(float(loss0.detach())) < 1e-6

    # Clipping check: large positive shift on positive advantage gets clipped at 1 + eps_clip
    logp_big = (logp_old + 1.0).requires_grad_(True)
    loss_c, mc = compute_grpo_token_ppo_loss(logp_big, logp_old, gm, torch.tensor([1.0, 1.0]), eps_clip=0.12)
    assert float(mc["clip_frac"]) == 1.0
    assert abs(float(loss_c.detach()) - (-1.12)) < 1e-5


def test_relaxed_v2_max_gguf_bytes_gates() -> None:
    v2_bytes = 10_774_552_352  # 10.0346 GiB (Nagi-v2-SOTA Zero-Donor)
    ok_def, reasons_def, _ = evaluate_e21_ood_hard_gate(
        file_bytes=v2_bytes, n_completed=192, n_missing=0, total_loops_3ch=0, total_truncs=0,
    )
    assert not ok_def and any("file_bytes" in r for r in reasons_def)

    ok_v2, reasons_v2, checks_v2 = evaluate_e21_ood_hard_gate(
        file_bytes=v2_bytes, n_completed=192, n_missing=0, total_loops_3ch=0, total_truncs=0,
        max_gguf_bytes=MAX_GGUF_BYTES_V2,
    )
    assert ok_v2 and checks_v2["size_ok"] and not reasons_v2

    # check_e20_kill_gates G8 size check
    u_val = {
        "fw_kl": 0.145, "fw_p99": 0.85, "fw_max": 3.5, "fw_frac_gt1": 0.008, "fw_margin": 0.12,
        "stem_kl": 0.14, "stem_p99": 0.80, "math_kl": 0.10, "code_kl": 0.09, "sci_kl": 0.14,
        "ctrl_clean_kl": 0.10, "beta_top10_fw": 0.975,
        "channels": {d: {"beta_top10": 0.975, "n_seqs": 16} for d in ("fineweb", "college_stem", "harmony_math", "harmony_code", "harmony_sci_chat")},
    }
    c_val = {
        "fw_kl": 0.135, "fw_p99": 0.78, "fw_max": 3.0, "fw_frac_gt1": 0.006, "fw_margin": 0.11,
        "stem_kl": 0.13, "stem_p99": 0.74, "math_kl": 0.09, "code_kl": 0.08, "sci_kl": 0.13,
        "ctrl_clean_kl": 0.07, "beta_top10_fw": 0.980,
        "channels": {d: {"beta_top10": 0.980, "n_seqs": 16} for d in ("fineweb", "college_stem", "harmony_math", "harmony_code", "harmony_sci_chat")},
    }
    ver = {"top1_matches": 3, "total": 3, "max_lp_diff": 0.01}
    smk = {"total_loops": 0, "total_truncs": 0, "pass": True}
    pass_def, rep_def = check_e20_kill_gates(c_val, u_val, ver, smk, gguf_bytes=v2_bytes, output_norm_ratio=1.0)
    assert not pass_def and not rep_def["gates"]["G8"]["size_ok"]
    pass_v2, rep_v2 = check_e20_kill_gates(c_val, u_val, ver, smk, gguf_bytes=v2_bytes, output_norm_ratio=1.0, max_gguf_bytes=MAX_GGUF_BYTES_V2)
    assert pass_v2 and rep_v2["gates"]["G8"]["size_ok"]
