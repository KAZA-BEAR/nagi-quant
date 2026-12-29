"""Rigorous local CPU unit tests for `sbdwr_datamine.py` & `modal_sbdwr.py` ($0 cloud spend)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nagi_quant.post_rco_codecs import TYPE_IQ2_XXS, TYPE_IQ4_XS
from nagi_quant.sbdwr_datamine import (
    StreamingMomentAccumulator,
    analyze_interface,
    compute_top_k_sparse_schur_map,
    evaluate_linear_error_on_heldout,
    run_real_ggml_quant_ablation,
    run_structured_pruning_benchmark,
    select_balanced_sequences,
    solve_multi_sink_weights,
)


def test_terriberry_streaming_moments_exact_under_extreme_dc_and_spikes() -> None:
    """Verify exact FP64 streaming M2/M3/M4 against full tensor under mu=1000, sigma=1e-3 & rare spikes."""
    torch.manual_seed(42)
    N, D = 2000, 16
    x = torch.randn((N, D), dtype=torch.float64)
    # Channel 0: extreme DC shift (mu=1000, sigma=1e-3 -> naive E[x^4] destroys precision!)
    x[:, 0] = 1000.0 + 1e-3 * x[:, 0]
    # Channel 1: rare specialist (p=0.005, amplitude=10 -> high kurtosis & m4/m2 ~ 100!)
    x[:, 1] = 0.0
    x[:10, 1] = 10.0
    # Channel 2: solid zero
    x[:, 2] = 0.0
    # Channel 3: cross-domain shifter (domain 4 shifted by +5.0)
    dom = torch.arange(N, dtype=torch.int32) % 5
    x[dom == 4, 3] += 5.0

    acc = StreamingMomentAccumulator(D, 5, torch.device("cpu"), N, sample_tokens=N, seed=7)
    # Feed irregular chunks!
    splits = [1, 7, 13, 299, 500, 1180]
    pos = 0
    for s in splits:
        acc.update(x[pos : pos + s], dom[pos : pos + s])
        pos += s
    assert pos == N
    res = acc.finalize()

    mu_ref = x.mean(dim=0)
    xc = x - mu_ref
    var_ref = xc.square().mean(dim=0)
    m3_ref = (xc ** 3).mean(dim=0)
    m4_ref = (xc ** 4).mean(dim=0)

    assert torch.allclose(res["mean"], mu_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(res["var"], var_ref, rtol=1e-10, atol=1e-12)
    assert torch.allclose(res["m3"], m3_ref, rtol=1e-9, atol=1e-10)
    assert torch.allclose(res["m4"], m4_ref, rtol=1e-9, atol=1e-10)

    # Check exact Spike-Energy m4/m2 for rare specialist p=0.005, a=10 -> ((1-p)^3 + p^3) a^2 = 98.5075
    expected_m4m2 = ((0.995 ** 3) + (0.005 ** 3)) * 100.0
    assert abs(float(res["m4_over_m2"][1].item()) - expected_m4m2) < 1e-6
    assert float(res["max_abs"][2].item()) == 0.0
    assert float(res["exact_zero_frac"][2].item()) == 1.0
    # Cross-domain shifter must have minimax_var >> pooled var on channel 3
    assert float(res["minimax_var"][3].item()) > float(res["var"][3].item()) * 2.0


def test_multi_sink_and_top_k_schur_recovery() -> None:
    """Verify exact T21c multi-sink DC cancellation and T21e Top-4 sparse Schur variance drop."""
    torch.manual_seed(123)
    N, D = 4000, 64
    z = torch.randn((N, D))
    # Channels 0..3 are strong DC sinks: mu=5, sigma=0.5 -> alpha_4 ~ 4 * 100 = 400!
    z[:, :4] = 5.0 + 0.5 * z[:, :4]
    # Pruned channel 60 is strongly correlated with kept channel 10 (rho ~ 0.95)
    z[:, 60] = 0.95 * z[:, 10] + 0.31 * torch.randn(N)

    mu = z.mean(dim=0)
    zc = z - mu
    sig = (zc.T @ zc) / float(N)

    c, c_mmse, alpha = solve_multi_sink_weights(mu[:4], sig[:4, :4], rel_ridge=1e-6)
    assert alpha > 300.0
    assert abs(float(torch.dot(c, mu[:4].double()).item()) - 1.0) < 1e-5
    # Verify exact Sherman-Morrison MMSE shrinkage c_mmse = (alpha / (1 + alpha)) * c!
    assert torch.allclose(c_mmse, c * (alpha / (1.0 + alpha)), rtol=1e-10, atol=1e-12)
    vc = z[:, :4].double() @ c
    assert abs(float(vc.mean().item()) - 1.0) < 1e-4
    assert float(vc.var(unbiased=False).item()) < 0.005

    p_idx = torch.tensor([60], dtype=torch.long)
    k_idx = torch.arange(60, dtype=torch.long)
    B, diag = compute_top_k_sparse_schur_map(sig, p_idx, k_idx, top_k=4, corr_thresh=0.25, ridge=1e-5)
    assert diag["frac_with_partner"] == 1.0
    assert diag["mean_r2_fit"] > 0.85
    assert abs(float(B[0, 10].item()) - 0.95) < 0.08


def test_structured_pruning_and_real_ggml_quant_ablation_end_to_end() -> None:
    """End-to-end synthetic check of 8-method structured pruning + real IQ4_XS/IQ2_XXS stock GGML ablation."""
    torch.manual_seed(999)
    N_fit, N_val = 600, 300
    d_out, d_in = 64, 512  # Exact multiple of QK_K = 256!

    def _gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        dom = torch.arange(n, dtype=torch.int32) % 5
        x = torch.randn((n, d_in)) * 0.5
        # Strong DC sink channels (0..31): high mean, low variance -> high alpha_256!
        x[:, :32] = 4.0 + 0.15 * torch.randn((n, 32))
        # High-DC low-variance pruneable channels (256..383): mu=2.0, std=0.05!
        x[:, 256:384] = 2.0 + 0.05 * torch.randn((n, 128))
        # Rare specialist channels (384..391): silent 99.67%, spike +5 on 2 tokens -> var~0.08 < med_var=0.25 (FLAP blindspot!)
        x[:, 384:392] = 0.0
        spike_rows = (dom == 4).nonzero(as_tuple=False).squeeze(-1)[:2]
        x[spike_rows, 384:392] = 5.0
        # Correlated twins (392..447 copy 32..87 with rho~0.95)
        x[:, 392:448] = 0.95 * x[:, 32:88] + 0.08 * torch.randn((n, 56))
        return x, dom

    X_fit, dom_fit = _gen(N_fit)
    X_val, dom_val = _gen(N_val)
    W_bf = (torch.randn((d_out, d_in)) * 0.1).to(torch.bfloat16)

    acc = StreamingMomentAccumulator(d_in, 5, torch.device("cpu"), N_fit, sample_tokens=N_fit, seed=11)
    acc.update(X_fit, dom_fit)
    mom = acc.finalize()
    xc = X_fit.float() - mom["mean"].float()[None, :]
    sig = (xc.T @ xc) / float(N_fit)

    # 1. Interface analyzer
    rep = analyze_interface(
        mom, sig, W_bf.float().square().sum(dim=0).double(),
        X_val_iface=X_val, dom_val_iface=dom_val, sink_block_size=256, compute_full_alpha=True,
    )
    assert rep["sink_capacity"]["alpha_top256"] > 100.0
    assert rep["sink_capacity"]["heldout_top256"]["val_alpha_eff"] > 50.0
    assert rep["census"]["rare_specialist_flap_blindspot"]["count"] >= 4

    # 2. Exact MSE = DC + Var decomposition identity
    m_check = evaluate_linear_error_on_heldout(X_val, dom_val, W_bf.float(), W_bf.float() * 0.9)
    assert abs(m_check["overall_mse"] - (m_check["dc_mse"] + m_check["var_mse"])) < 1e-6

    # 3. 11-method structured pruning benchmark (prune 256 out of 512)
    pr_res = run_structured_pruning_benchmark(
        W_bf, mom, sig, X_val, dom_val, prune_counts=(256,), sink_block_size=256, chunk_tokens=128
    )
    m = pr_res["prune_256"]["methods"]
    # Zero-bias multi-sink + Top-4 Schur must beat naive zero-bias FLAP AND Wanda on held-out MSE!
    assert m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] < m["flap_zero_bias"]["overall_mse"]
    assert m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] < m["wanda_struct"]["overall_mse"]
    assert m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] < m["flap_zero_bias"]["overall_mse"]
    assert m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] < m["wanda_struct"]["overall_mse"]

    # 4. Real GGML quantization ablation (`IQ4_XS` & `IQ2_XXS`, stock bytes verified including Q3d/Q3e!)
    q_res = run_real_ggml_quant_ablation(
        W_bf, mom["mean"], sig, X_val, dom_val,
        qtypes=(TYPE_IQ4_XS, TYPE_IQ2_XXS), sink_block_size=256, cdq_passes=1, chunk_tokens=128,
        head_dim_for_wreath=128,
    )
    for qname in ("IQ4_XS", "IQ2_XXS"):
        qr = q_res["qtypes"][qname]
        for k in (
            "Q1_H_base_stock",
            "Q2_Sigma_only_stock",
            "Q3a_Sigma_SinkContinuous_oracle",
            "Q3b_Sigma_SinkStockRequant_DC",
            "Q3c_Sigma_SinkStockRequant_FullH",
            "Q3d_NoPerm_InPlace_SinkBlock_FullH",
            "Q3e_HeadAligned_GstockEco_FullH",
            "Q4_SBDWR_PermPack_H_stock",
        ):
            assert math.isfinite(qr[k]["overall_mse"]) and qr[k]["overall_mse"] > 0.0
        # Continuous sink post-hoc must kill DC MSE compared to Q2_Sigma_only!
        assert qr["Q3a_Sigma_SinkContinuous_oracle"]["dc_mse"] < qr["Q2_Sigma_only_stock"]["dc_mse"]


def test_select_balanced_sequences_and_modal_dry_run() -> None:
    seqs = [[i] * (50 + i) for i in range(100)]
    doms = [i % 5 for i in range(100)]
    s_seqs, s_doms = select_balanced_sequences(seqs, doms, per_domain=6, max_seq_len=64, seed=9)
    assert len(s_seqs) == 30
    assert all(len(s) <= 64 for s in s_seqs)
    assert [s_doms.count(d) for d in range(5)] == [6, 6, 6, 6, 6]

    repo_root = Path(__file__).resolve().parents[1]
    out = subprocess.check_output(
        [sys.executable, str(repo_root / "scripts/modal_sbdwr.py"), "--dry-run"],
        text=True,
    )
    payload = json.loads(out)
    assert payload["status"] == "dry_run_ok"
    assert payload["vram_projection_gb"]["fits_h200_cleanly"] is True
    assert payload["server_bounds"]["gpu"] == "H200"
    assert payload["server_bounds"]["retries"] == 0


def test_universal_hf_hook_engine_swiglu_and_opt_relu() -> None:
    """Verify `sbdwr_universal.datamine_hf_model` on BOTH SwiGLU (`model.layers`) and ReLU (`model.decoder.layers`)."""
    import torch.nn as nn
    from types import SimpleNamespace
    from nagi_quant.sbdwr_universal import datamine_hf_model

    class _ToySwiGLULayer(nn.Module):
        def __init__(self, d: int, d_ff: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_norm = nn.LayerNorm(d)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(d, d_ff, bias=False)
            self.mlp.up = nn.Linear(d, d_ff, bias=False)
            self.mlp.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.self_attn.o_proj(x)
            return h + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate(h)) * self.mlp.up(h))

    class _ToySwiGLUModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_act="silu")
            self.model = nn.Module()
            self.model.embed = nn.Embedding(128, 256)
            self.model.layers = nn.ModuleList([_ToySwiGLULayer(256, 512) for _ in range(2)])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            x = self.model.embed(input_ids)
            for lyr in self.model.layers:
                x = lyr(x)
            return x

    class _ToyOPTLayer(nn.Module):
        def __init__(self, d: int, d_ff: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.out_proj = nn.Linear(d, d, bias=True)
            self.fc1 = nn.Linear(d, d_ff, bias=True)
            self.fc2 = nn.Linear(d_ff, d, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.self_attn.out_proj(x)
            return h + self.fc2(torch.relu(self.fc1(h)))

    class _ToyOPTModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(activation_function="relu")
            self.model = nn.Module()
            self.model.embed = nn.Embedding(128, 256)
            self.model.decoder = nn.Module()
            self.model.decoder.layers = nn.ModuleList([_ToyOPTLayer(256, 512) for _ in range(2)])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            x = self.model.embed(input_ids)
            for lyr in self.model.decoder.layers:
                x = lyr(x)
            return x

    torch.manual_seed(77)
    fit_ids = torch.randint(0, 128, (20, 16))
    fit_doms = torch.arange(20, dtype=torch.int32) % 5
    val_ids = torch.randint(0, 128, (10, 16))
    val_doms = torch.arange(10, dtype=torch.int32) % 5

    for mdl, name, exp_bias in ((_ToySwiGLUModel(), "toy-swiglu", False), (_ToyOPTModel(), "toy-opt-relu", True)):
        rep = datamine_hf_model(
            mdl, fit_ids, fit_doms, val_ids, val_doms,
            model_name=name, device=torch.device("cpu"), batch_size=4, n_probes=2, cdq_passes=1,
        )
        assert rep["meta"]["has_ffn_down_bias"] is exp_bias
        assert rep["meta"]["is_qk_k_256_aligned"] is True
        assert len(rep["all_layer_census"]) == 2
        assert "L00" in rep["probes"] and "L01" in rep["probes"]
        assert "IQ4_XS" in rep["probes"]["L00"]["ffn_down_quant"]["qtypes"]
        assert "IQ2_XXS" in rep["probes"]["L00"]["ffn_down_quant"]["qtypes"]
        assert "prune_256" in rep["probes"]["L00"]["ffn_down_pruning"]

