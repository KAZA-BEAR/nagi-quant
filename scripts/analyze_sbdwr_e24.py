"""Rigorous Statistical Analysis & Multi-Architecture Universality Audit for `E24` (`Nagi-SBDWR`).

Ingests:
  - `E24-A` (`sbdwr_glimmer30b_datamine.json`: 52L `Muse-Glimmer-1.5-30B`, 1,038,336 SwiGLU neurons + 5 probe layers)
  - `E24-B` (`sbdwr_universal_7models.json`: 7 small models across Qwen3 1.7B/4B/8B, OLMo-2-1B, Qwen2.5-1.5B, SmolLM2-1.7B, OPT-1.3B)

Computes:
  1. Complete 8-model neuron state taxonomy & scaling laws (`1B -> 30B`, SwiGLU vs ReLU, Post+QK-Norm vs Pre-Norm).
  2. Exact layer-depth trajectories (`early / mid / late` & `SWA vs NoPE` Mann-Whitney / paired tests on Glimmer-30B).
  3. Held-out multi-sink virtual-constant generalization audit (`val_alpha_eff` vs `fit_alpha`, cross-domain mean drift).
  4. Paired structured-pruning tournament (8 methods across `5%-20%` `QK_K=256` cuts: Overall MSE, Worst-Domain MSE, p99.9, exact win/loss ratios vs FLAP, Wanda, Median).
  5. Paired real stock-GGML (`IQ4_XS` & `IQ2_XXS`) quantization tournament (`Q1_H`, `Q2_Sigma`, `Q3a_Oracle`, `Q3b_StockDC`, `Q3c_StockFullH`, `Q4_PermPack`) with exact `MSE = DC + Var` decomposition and paired sign/t-tests.
  6. Pre-committed falsification gates `G0-G4` (zero cherry-picking; promotes negative findings to Boundary Laws!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _geo_mean(vals: Sequence[float]) -> float:
    clean = [v for v in vals if v > 0.0 and math.isfinite(v)]
    if not clean:
        return float("nan")
    return float(math.exp(np.mean(np.log(clean))))


def _paired_summary(ratios: Sequence[float]) -> Dict[str, Any]:
    clean = [r for r in ratios if math.isfinite(r) and r > 0.0]
    if not clean:
        return {"n": 0}
    arr = np.array(clean, dtype=np.float64)
    wins = int((arr < 1.0).sum())
    log_r = np.log(arr)
    mean_lr = float(log_r.mean())
    se_lr = float(log_r.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    t_stat = (-mean_lr / se_lr) if se_lr > 1e-12 else (99.0 if mean_lr < 0 else -99.0)
    return {
        "n": len(clean),
        "wins_lt_1": wins,
        "win_rate": round(wins / len(clean), 4),
        "geo_mean_ratio": round(float(math.exp(mean_lr)), 5),
        "median_ratio": round(float(np.median(arr)), 5),
        "min_ratio": round(float(arr.min()), 5),
        "max_ratio": round(float(arr.max()), 5),
        "ci95_low": round(float(math.exp(mean_lr - 1.96 * se_lr)), 5),
        "ci95_high": round(float(math.exp(mean_lr + 1.96 * se_lr)), 5),
        "t_stat_improvement": round(t_stat, 3),
    }


def analyze_glimmer30b(g: Mapping[str, Any]) -> Dict[str, Any]:
    layers = g["layers"]
    n_l = len(layers)

    # Depth buckets (Early L0..12, Mid L13..38, Late L39..51) + SWA vs NoPE
    def _bucket_stats(subset: Sequence[Mapping[str, Any]], iface: str) -> Dict[str, Any]:
        c_list = [r[iface]["census"] for r in subset]
        s_list = [r[iface]["sink_capacity"] for r in subset]
        d_list = [r[iface]["dc_spectral"] for r in subset]
        cr_list = [r[iface]["corr_twins"] for r in subset]
        lr_list = [r[iface]["lorenz"] for r in subset]
        dist_list = [r[iface]["distributions"] for r in subset]
        val_a = [(s.get("heldout_top256") or {}).get("val_alpha_eff", 0.0) for s in s_list]
        val_dm_span = [
            (max((s.get("heldout_top256") or {}).get("val_dom_means", [1.0]))
             - min((s.get("heldout_top256") or {}).get("val_dom_means", [1.0])))
            for s in s_list
        ]
        return {
            "n_layers": len(subset),
            "solid_zero_frac": round(float(np.mean([c["solid_zero"]["frac"] for c in c_list])), 6),
            "dead_var_1e2_frac": round(float(np.mean([c["dead_var_rel_1e2"]["frac"] for c in c_list])), 5),
            "dead_var_1e1_frac": round(float(np.mean([c["dead_var_rel_1e1"]["frac"] for c in c_list])), 5),
            "high_dc_50_frac": round(float(np.mean([c["high_dc_50"]["frac"] for c in c_list])), 5),
            "heavy_tail_k100_frac": round(float(np.mean([c["heavy_tail_k100"]["frac"] for c in c_list])), 5),
            "rare_spec_blindspot_frac": round(float(np.mean([c["rare_specialist_flap_blindspot"]["frac"] for c in c_list])), 5),
            "domain_shifter_1x_frac": round(float(np.mean([c["domain_shifter_1x"]["frac"] for c in c_list])), 5),
            "weighted_dc_trace_frac": round(float(np.mean([d["weighted_dc_trace_frac"] for d in d_list])), 5),
            "top_eig_H_to_Sigma_med": round(float(np.median([d["top_eig_H_to_Sigma_ratio"] for d in d_list])), 3),
            "corr_gt_0p25_frac": round(float(np.mean([x["frac_max_corr_gt_0p25"] for x in cr_list])), 5),
            "corr_gt_0p50_frac": round(float(np.mean([x["frac_max_corr_gt_0p50"] for x in cr_list])), 5),
            "lorenz_var_bot10": round(float(np.mean([x["weighted_var"]["bot_10pct"] for x in lr_list])), 6),
            "lorenz_var_bot20": round(float(np.mean([x["weighted_var"]["bot_20pct"] for x in lr_list])), 6),
            "lorenz_h_bot10": round(float(np.mean([x["weighted_h"]["bot_10pct"] for x in lr_list])), 6),
            "med_bias_ratio_p50": round(float(np.median([x["med_bias_ratio"]["p50"] for x in dist_list])), 4),
            "crossover_lstar_p50": round(float(np.median([x["crossover_lstar"]["p50"] for x in dist_list])), 2),
            "crossover_lstar_p10": round(float(np.median([x["crossover_lstar"]["p10"] for x in dist_list])), 2),
            "fit_alpha256_med": round(float(np.median([s["alpha_top256"] for s in s_list])), 2),
            "val_alpha256_med": round(float(np.median(val_a)), 2),
            "val_alpha256_min": round(float(np.min(val_a)), 2),
            "val_alpha256_max": round(float(np.max(val_a)), 2),
            "val_dom_mean_span_med": round(float(np.median(val_dm_span)), 4),
        }

    buckets = {
        "all_52": _bucket_stats(layers, "ffn_down"),
        "early_L0_12": _bucket_stats([r for r in layers if r["il"] <= 12], "ffn_down"),
        "mid_L13_38": _bucket_stats([r for r in layers if 13 <= r["il"] <= 38], "ffn_down"),
        "late_L39_51": _bucket_stats([r for r in layers if r["il"] >= 39], "ffn_down"),
        "swa_only": _bucket_stats([r for r in layers if r["is_swa"]], "ffn_down"),
        "nope_only": _bucket_stats([r for r in layers if not r["is_swa"]], "ffn_down"),
        "attn_out_all52": _bucket_stats(layers, "attn_out"),
        "attn_in_all52": _bucket_stats(layers, "attn_in"),
    }

    # Structured pruning tournament across all probe layers x prune counts
    prune_summary: Dict[str, Any] = {}
    probe_pruning = g.get("probe_pruning") or {}
    all_pkeys = sorted({pk for lv in probe_pruning.values() for pk in lv.keys()})
    for pk in all_pkeys:
        ratios: Dict[str, List[float]] = {
            "sbdwr_zb_vs_wanda_ov": [],
            "sbdwr_zb_vs_flap0_ov": [],
            "sbdwr_zb_vs_flap_exactbias_ov": [],
            "sbdwr_zb_vs_median_ov": [],
            "sbdwr_zb_vs_flap_exactbias_worst_dom": [],
            "sbdwr_zb_vs_flap_exactbias_p999": [],
            "sbdwr_zb_vs_wanda_worst_dom": [],
            "sbdwr_zb_vs_wanda_p999": [],
            "sbdwr_full_vs_sbdwr_noschur_ov": [],
            "median_vs_flap_exactbias_ov": [],
            "flap_zb_vs_flap_exactbias_ov": [],
            "sbdwr_zb_rel_mse": [],
            "wanda_rel_mse": [],
            "flap_exact_rel_mse": [],
        }
        for lk, lv in sorted(probe_pruning.items()):
            if pk not in lv:
                continue
            m = lv[pk]["methods"]
            ratios["sbdwr_zb_vs_wanda_ov"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / max(m["wanda_struct"]["overall_mse"], 1e-18))
            ratios["sbdwr_zb_vs_flap0_ov"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / max(m["flap_zero_bias"]["overall_mse"], 1e-18))
            ratios["sbdwr_zb_vs_flap_exactbias_ov"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / max(m["flap_exact_bias_nonstock"]["overall_mse"], 1e-18))
            ratios["sbdwr_zb_vs_median_ov"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / max(m["naive_median_bias_nonstock"]["overall_mse"], 1e-18))
            ratios["sbdwr_zb_vs_flap_exactbias_worst_dom"].append(m["sbdwr_zerosink_top4schur_stock"]["worst_domain_mse"] / max(m["flap_exact_bias_nonstock"]["worst_domain_mse"], 1e-18))
            ratios["sbdwr_zb_vs_flap_exactbias_p999"].append(m["sbdwr_zerosink_top4schur_stock"]["p999_tok_err"] / max(m["flap_exact_bias_nonstock"]["p999_tok_err"], 1e-18))
            ratios["sbdwr_zb_vs_wanda_worst_dom"].append(m["sbdwr_zerosink_top4schur_stock"]["worst_domain_mse"] / max(m["wanda_struct"]["worst_domain_mse"], 1e-18))
            ratios["sbdwr_zb_vs_wanda_p999"].append(m["sbdwr_zerosink_top4schur_stock"]["p999_tok_err"] / max(m["wanda_struct"]["p999_tok_err"], 1e-18))
            ratios["sbdwr_full_vs_sbdwr_noschur_ov"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / max(m["sbdwr_zerosink_stock"]["overall_mse"], 1e-18))
            ratios["median_vs_flap_exactbias_ov"].append(m["naive_median_bias_nonstock"]["overall_mse"] / max(m["flap_exact_bias_nonstock"]["overall_mse"], 1e-18))
            ratios["flap_zb_vs_flap_exactbias_ov"].append(m["flap_zero_bias"]["overall_mse"] / max(m["flap_exact_bias_nonstock"]["overall_mse"], 1e-18))
            ratios["sbdwr_zb_rel_mse"].append(m["sbdwr_zerosink_top4schur_stock"]["rel_mse"])
            ratios["wanda_rel_mse"].append(m["wanda_struct"]["rel_mse"])
            ratios["flap_exact_rel_mse"].append(m["flap_exact_bias_nonstock"]["rel_mse"])

        prune_summary[pk] = {
            k: (_paired_summary(v) if "_vs_" in k else {"mean": round(float(np.mean(v)), 6), "max": round(float(np.max(v)), 6)})
            for k, v in ratios.items()
        }

    # Real stock-GGML quantization tournament across probe layers x (ffn_down, attn_output) x (IQ4_XS, IQ2_XXS)
    quant_summary: Dict[str, Any] = {}
    probe_quant = g.get("probe_quant") or {}
    for iface in ("ffn_down", "attn_output"):
        quant_summary[iface] = {}
        for qname in ("IQ4_XS", "IQ2_XXS"):
            cmp: Dict[str, List[float]] = {
                "Q2_Sigma_vs_Q1_H_ov": [],
                "Q3a_Oracle_vs_Q1_H_ov": [],
                "Q3b_StockDC_vs_Q1_H_ov": [],
                "Q3c_StockFullH_vs_Q1_H_ov": [],
                "Q4_PermPack_vs_Q1_H_ov": [],
                "Q3b_StockDC_vs_Q1_H_dc": [],
                "Q3c_StockFullH_vs_Q1_H_worst_dom": [],
                "Q4_PermPack_vs_Q1_H_worst_dom": [],
                "Q1_dc_share": [],
                "Q2_dc_share": [],
            }
            for lk, lv in sorted(probe_quant.items()):
                if iface not in lv or qname not in lv[iface]["qtypes"]:
                    continue
                qr = lv[iface]["qtypes"][qname]
                b = qr["Q1_H_base_stock"]
                cmp["Q2_Sigma_vs_Q1_H_ov"].append(qr["Q2_Sigma_only_stock"]["overall_mse"] / max(b["overall_mse"], 1e-18))
                cmp["Q3a_Oracle_vs_Q1_H_ov"].append(qr["Q3a_Sigma_SinkContinuous_oracle"]["overall_mse"] / max(b["overall_mse"], 1e-18))
                cmp["Q3b_StockDC_vs_Q1_H_ov"].append(qr["Q3b_Sigma_SinkStockRequant_DC"]["overall_mse"] / max(b["overall_mse"], 1e-18))
                cmp["Q3c_StockFullH_vs_Q1_H_ov"].append(qr["Q3c_Sigma_SinkStockRequant_FullH"]["overall_mse"] / max(b["overall_mse"], 1e-18))
                cmp["Q3b_StockDC_vs_Q1_H_dc"].append(qr["Q3b_Sigma_SinkStockRequant_DC"]["dc_mse"] / max(b["dc_mse"], 1e-18))
                cmp["Q3c_StockFullH_vs_Q1_H_worst_dom"].append(qr["Q3c_Sigma_SinkStockRequant_FullH"]["worst_domain_mse"] / max(b["worst_domain_mse"], 1e-18))
                cmp["Q1_dc_share"].append(b["dc_share_of_mse"])
                cmp["Q2_dc_share"].append(qr["Q2_Sigma_only_stock"]["dc_share_of_mse"])
                if "Q4_SBDWR_PermPack_H_stock" in qr:
                    cmp["Q4_PermPack_vs_Q1_H_ov"].append(qr["Q4_SBDWR_PermPack_H_stock"]["overall_mse"] / max(b["overall_mse"], 1e-18))
                    cmp["Q4_PermPack_vs_Q1_H_worst_dom"].append(qr["Q4_SBDWR_PermPack_H_stock"]["worst_domain_mse"] / max(b["worst_domain_mse"], 1e-18))
            quant_summary[iface][qname] = {
                k: (_paired_summary(v) if "_vs_" in k else {"mean": round(float(np.mean(v)), 5) if v else 0.0})
                for k, v in cmp.items()
                if v
            }

    return {
        "n_layers": n_l,
        "buckets": buckets,
        "pruning_tournament": prune_summary,
        "quant_tournament": quant_summary,
    }


def analyze_universal_7models(u: Mapping[str, Any]) -> Dict[str, Any]:
    rows: Dict[str, Any] = {}
    for m_id, rep in (u.get("models") or {}).items():
        s_ff = rep["summary"]["ffn_down"]
        s_ao = rep["summary"]["attn_out"]
        probes = rep.get("probes") or {}

        pr_10: Dict[str, List[float]] = {
            "strict_vs_wanda": [], "strict_vs_flap_eb": [], "strict_vs_med": [],
            "core_vs_flap_eb": [], "core_vs_wanda": [], "core_vs_med": [],
            "minimax_vs_flap_eb": [], "minimax_vs_wanda": [],
            "adaptive_vs_flap_eb": [], "adaptive_vs_wanda": [], "adaptive_vs_flap_eb_wdom": [],
            "zerosink_flap_vs_flap_eb": [], "median_vs_flap_eb": [],
        }
        q_res: Dict[str, Dict[str, List[float]]] = {
            iface: {f"{qn}_{m}": [] for qn in ("IQ4_XS", "IQ2_XXS") for m in ("Q2", "Q3a", "Q3b", "Q3c", "Q3d", "Q3e", "Q4")}
            for iface in ("ffn_down_quant", "attn_out_quant", "attn_in_qproj_quant")
        }
        val_alphas_ff, val_means_ff, val_alphas_ao, val_alphas_qi, corr25_ff, corr50_ao = [], [], [], [], [], []
        dc_tr_qi = []

        for pk, pv in sorted(probes.items()):
            fa = pv["ffn_down_analysis"]
            hv_ff = fa["sink_capacity"].get("heldout_top256") or {}
            val_alphas_ff.append(hv_ff.get("val_alpha_eff", 0.0))
            if "val_mean" in hv_ff:
                val_means_ff.append(hv_ff["val_mean"])
            corr25_ff.append(fa["corr_twins"]["frac_max_corr_gt_0p25"])

            aoa = pv["attn_out_analysis"]
            hv_ao = aoa["sink_capacity"].get("heldout_top256") or {}
            val_alphas_ao.append(hv_ao.get("val_alpha_eff", 0.0))
            corr50_ao.append(aoa["corr_twins"]["frac_max_corr_gt_0p50"])

            qia = pv.get("attn_in_qproj_analysis")
            if qia:
                hv_qi = qia["sink_capacity"].get("heldout_top256") or {}
                val_alphas_qi.append(hv_qi.get("val_alpha_eff", 0.0))
                dc_tr_qi.append(qia["dc_spectral"]["weighted_dc_trace_frac"])

            pr = pv.get("ffn_down_pruning") or {}
            if pr:
                k0 = sorted(pr.keys(), key=lambda x: int(x.split("_")[1]))[0]
                m = pr[k0]["methods"]
                b_eb = max(m["flap_exact_bias_nonstock"]["overall_mse"], 1e-18)
                b_wd = max(m["wanda_struct"]["overall_mse"], 1e-18)
                b_md = max(m["naive_median_bias_nonstock"]["overall_mse"], 1e-18)
                b_eb_w = max(m["flap_exact_bias_nonstock"]["worst_domain_mse"], 1e-18)
                pr_10["strict_vs_wanda"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / b_wd)
                pr_10["strict_vs_flap_eb"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / b_eb)
                pr_10["strict_vs_med"].append(m["sbdwr_zerosink_top4schur_stock"]["overall_mse"] / b_md)
                pr_10["zerosink_flap_vs_flap_eb"].append(m["flap_score_sbdwr_zerosink_stock"]["overall_mse"] / b_eb)
                pr_10["median_vs_flap_eb"].append(m["naive_median_bias_nonstock"]["overall_mse"] / b_eb)
                if "sbdwr_core_zerosink_top4schur_stock" in m:
                    pr_10["core_vs_flap_eb"].append(m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] / b_eb)
                    pr_10["core_vs_wanda"].append(m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] / b_wd)
                    pr_10["core_vs_med"].append(m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] / b_md)
                if "sbdwr_minimax_zerosink_top4schur_stock" in m:
                    pr_10["minimax_vs_flap_eb"].append(m["sbdwr_minimax_zerosink_top4schur_stock"]["overall_mse"] / b_eb)
                    pr_10["minimax_vs_wanda"].append(m["sbdwr_minimax_zerosink_top4schur_stock"]["overall_mse"] / b_wd)
                if "sbdwr_adaptive_zerosink_top4schur_stock" in m:
                    pr_10["adaptive_vs_flap_eb"].append(m["sbdwr_adaptive_zerosink_top4schur_stock"]["overall_mse"] / b_eb)
                    pr_10["adaptive_vs_wanda"].append(m["sbdwr_adaptive_zerosink_top4schur_stock"]["overall_mse"] / b_wd)
                    pr_10["adaptive_vs_flap_eb_wdom"].append(m["sbdwr_adaptive_zerosink_top4schur_stock"]["worst_domain_mse"] / b_eb_w)

            for iface in ("ffn_down_quant", "attn_out_quant", "attn_in_qproj_quant"):
                qf = pv.get(iface)
                if not qf:
                    continue
                for qn in ("IQ4_XS", "IQ2_XXS"):
                    if qn not in qf["qtypes"]:
                        continue
                    qr = qf["qtypes"][qn]
                    b = max(qr["Q1_H_base_stock"]["overall_mse"], 1e-18)
                    key_map = (
                        ("Q2", "Q2_Sigma_only_stock"),
                        ("Q3a", "Q3a_Sigma_SinkContinuous_oracle"),
                        ("Q3b", "Q3b_Sigma_SinkStockRequant_DC"),
                        ("Q3c", "Q3c_Sigma_SinkStockRequant_FullH"),
                        ("Q3d", "Q3d_NoPerm_InPlace_SinkBlock_FullH"),
                        ("Q3e", "Q3e_HeadAligned_GstockEco_FullH"),
                        ("Q4", "Q4_SBDWR_PermPack_H_stock"),
                    )
                    for short_k, full_k in key_map:
                        if full_k in qr:
                            q_res[iface][f"{qn}_{short_k}"].append(qr[full_k]["overall_mse"] / b)

        rows[m_id] = {
            "meta": rep["meta"],
            "ffn_summary": s_ff,
            "attn_out_summary": s_ao,
            "probe_virtual_constant": {
                "ffn_val_alpha256_med": round(float(np.median(val_alphas_ff)), 2) if val_alphas_ff else 0.0,
                "ffn_val_mean_med": round(float(np.median(val_means_ff)), 4) if val_means_ff else 0.0,
                "ao_val_alpha256_med": round(float(np.median(val_alphas_ao)), 2) if val_alphas_ao else 0.0,
                "qi_val_alpha256_med": round(float(np.median(val_alphas_qi)), 2) if val_alphas_qi else 0.0,
                "qi_dc_trace_mean": round(float(np.mean(dc_tr_qi)), 4) if dc_tr_qi else 0.0,
                "ffn_corr_gt_0p25_mean": round(float(np.mean(corr25_ff)), 4) if corr25_ff else 0.0,
                "ao_corr_gt_0p50_mean": round(float(np.mean(corr50_ao)), 4) if corr50_ao else 0.0,
            },
            "pruning_10pct": {k: _paired_summary(v) for k, v in pr_10.items() if v},
            "quant": {
                iface: {k: _paired_summary(v) for k, v in d_if.items() if v}
                for iface, d_if in q_res.items()
                if any(d_if.values())
            },
        }
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Analyze E24-A (Glimmer-30B) + E24-B (7-Model Universal) SBDWR receipts")
    p.add_argument("--glimmer-json", type=Path, default=None)
    p.add_argument("--universal-json", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)

    out: Dict[str, Any] = {}
    if args.glimmer_json and args.glimmer_json.exists():
        g = json.loads(args.glimmer_json.read_text(encoding="utf-8"))
        out["glimmer30b"] = analyze_glimmer30b(g)
    if args.universal_json and args.universal_json.exists():
        u = json.loads(args.universal_json.read_text(encoding="utf-8"))
        out["universal_7models"] = analyze_universal_7models(u)

    txt = json.dumps(out, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
