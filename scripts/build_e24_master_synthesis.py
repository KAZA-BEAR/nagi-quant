"""Build immutable cross-architecture statistical synthesis receipt for `E24` (`Nagi-SBDWR`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _paired_stats(ratios: Sequence[float]) -> Dict[str, Any]:
    clean = [float(r) for r in ratios if math.isfinite(r) and r > 0.0]
    if not clean:
        return {"n": 0}
    arr = np.array(clean, dtype=np.float64)
    lr = np.log(arr)
    mean_lr = float(lr.mean())
    se_lr = float(lr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    t_imp = (-mean_lr / se_lr) if se_lr > 1e-12 else (99.0 if mean_lr < 0 else -99.0)
    return {
        "n": len(clean),
        "wins_lt_1": int((arr < 1.0).sum()),
        "win_rate": round(float((arr < 1.0).mean()), 4),
        "geo_mean": round(float(math.exp(mean_lr)), 5),
        "median": round(float(np.median(arr)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
        "ci95_low": round(float(math.exp(mean_lr - 1.96 * se_lr)), 5),
        "ci95_high": round(float(math.exp(mean_lr + 1.96 * se_lr)), 5),
        "t_stat_imp": round(t_imp, 3),
    }


def main() -> None:
    glimmer_path = REPO / "runs/receipts/sbdwr_e24_glimmer30b_v2/sbdwr_glimmer30b_datamine.ckpt.json"
    hf_paths = [
        REPO / "runs/receipts/sbdwr_e24_universal_7models_v1/models/Qwen__Qwen3-1.7B.json",
        REPO / "runs/receipts/sbdwr_e24_universal_a100_v1/models/allenai__OLMo-2-0425-1B.json",
        REPO / "runs/receipts/sbdwr_e24_universal_a100_v1/models/Qwen__Qwen2.5-1.5B.json",
        REPO / "runs/receipts/sbdwr_e24_universal_final3_v1/models/HuggingFaceTB__SmolLM2-1.7B.json",
        REPO / "runs/receipts/sbdwr_e24_universal_final3_v1/models/facebook__opt-1.3b.json",
        REPO / "runs/receipts/sbdwr_e24_universal_final3_v1/models/Qwen__Qwen3-8B.json",
    ]

    pooled: Dict[str, List[float]] = {
        "prune_median_vs_flap_eb": [],
        "prune_zerosink_flap_vs_flap_eb": [],
        "prune_sbdwr_core_vs_flap_eb": [],
        "prune_sbdwr_core_vs_wanda": [],
        "quant_iq2_ao_Q2_vs_Q1": [],
        "quant_iq2_ao_Q3a_vs_Q1": [],
        "quant_iq2_ao_Q3c_vs_Q1": [],
        "quant_iq2_ao_Q3d_vs_Q1": [],
        "quant_iq2_ao_Q3e_vs_Q1": [],
        "quant_iq4_ao_Q3a_vs_Q1": [],
        "quant_iq4_ao_Q3e_vs_Q1": [],
        "quant_iq2_ffn_Q4permpack_vs_Q1": [],
        "quant_iq4_ffn_Q4permpack_vs_Q1": [],
    }
    models_table: List[Dict[str, Any]] = []
    total_ffn_neurons = 0
    total_ao_channels = 0

    # 1. Glimmer-30B
    g = json.loads(glimmer_path.read_text(encoding="utf-8"))
    g_layers = g["layers"]
    n_gl = len(g_layers)
    g_ffn_n = n_gl * 19968
    g_ao_n = n_gl * 4096
    total_ffn_neurons += g_ffn_n
    total_ao_channels += g_ao_n

    ff_va = [(r["ffn_down"]["sink_capacity"]["heldout_top256"]["val_alpha_eff"]) for r in g_layers]
    ao_va = [(r["attn_out"]["sink_capacity"]["heldout_top256"]["val_alpha_eff"]) for r in g_layers]
    ff_vm = [(r["ffn_down"]["sink_capacity"]["heldout_top256"]["val_mean"]) for r in g_layers]

    g_ao_q2_q3c, g_pr_med, g_pr_zs, g_q4p_iq2 = [], [], [], []
    for lk, lv in sorted(g["probe_pruning"].items()):
        m = lv["prune_2048"]["methods"]  # 10.26% cut
        b_eb = m["flap_exact_bias_nonstock"]["overall_mse"]
        b_wd = m["wanda_struct"]["overall_mse"]
        r_med = m["naive_median_bias_nonstock"]["overall_mse"] / b_eb
        r_zs = m["flap_score_sbdwr_zerosink_stock"]["overall_mse"] / b_eb
        pooled["prune_median_vs_flap_eb"].append(r_med)
        pooled["prune_zerosink_flap_vs_flap_eb"].append(r_zs)
        # Note: Glimmer v2 ran before sbdwr_core was separated; use flap_score_zerosink for conservative non-schur floor
        g_pr_med.append(r_med)
        g_pr_zs.append(r_zs)
    for lk, lv in sorted(g["probe_quant"].items()):
        for qn, key_p in (("IQ2_XXS", "quant_iq2_ffn_Q4permpack_vs_Q1"), ("IQ4_XS", "quant_iq4_ffn_Q4permpack_vs_Q1")):
            qr = lv["ffn_down"]["qtypes"][qn]
            r_p = qr["Q4_SBDWR_PermPack_H_stock"]["overall_mse"] / qr["Q1_H_base_stock"]["overall_mse"]
            pooled[key_p].append(r_p)
            if qn == "IQ2_XXS":
                g_q4p_iq2.append(r_p)
        qr_ao2 = lv["attn_output"]["qtypes"]["IQ2_XXS"]
        b2 = qr_ao2["Q1_H_base_stock"]["overall_mse"]
        pooled["quant_iq2_ao_Q2_vs_Q1"].append(qr_ao2["Q2_Sigma_only_stock"]["overall_mse"] / b2)
        pooled["quant_iq2_ao_Q3a_vs_Q1"].append(qr_ao2["Q3a_Sigma_SinkContinuous_oracle"]["overall_mse"] / b2)
        r_c = qr_ao2["Q3c_Sigma_SinkStockRequant_FullH"]["overall_mse"] / b2
        pooled["quant_iq2_ao_Q3c_vs_Q1"].append(r_c)
        g_ao_q2_q3c.append(r_c)
        qr_ao4 = lv["attn_output"]["qtypes"]["IQ4_XS"]
        pooled["quant_iq4_ao_Q3a_vs_Q1"].append(
            qr_ao4["Q3a_Sigma_SinkContinuous_oracle"]["overall_mse"] / qr_ao4["Q1_H_base_stock"]["overall_mse"]
        )

    models_table.append({
        "model": "Muse-Glimmer-1.5-30B",
        "arch": "muse-glimmer (SWA+NoPE, attn_gate, Post+QK-Norm)",
        "activation": "swiglu",
        "has_linear_bias": False,
        "layers_audited": n_gl,
        "ffn_neurons": g_ffn_n,
        "solid_zero_frac": round(float(np.mean([r["ffn_down"]["census"]["solid_zero"]["frac"] for r in g_layers])), 6),
        "exact_zero_tok_gt90_frac": round(float(np.mean([r["ffn_down"]["census"]["exact_bf16_zero_tok_gt90pct"]["frac"] for r in g_layers])), 6),
        "dead_var_1e2_frac": round(float(np.mean([r["ffn_down"]["census"]["dead_var_rel_1e2"]["frac"] for r in g_layers])), 6),
        "rare_spec_blindspots": int(sum(r["ffn_down"]["census"]["rare_specialist_flap_blindspot"]["count"] for r in g_layers)),
        "ffn_val_alpha256_med": round(float(np.median(ff_va)), 2),
        "ffn_val_mean_med": round(float(np.median(ff_vm)), 4),
        "ao_val_alpha256_med": round(float(np.median(ao_va)), 2),
        "iq2_ao_Q3c_geomean": _paired_stats(g_ao_q2_q3c)["geo_mean"],
        "iq2_ffn_Q4permpack_geomean": _paired_stats(g_q4p_iq2)["geo_mean"],
    })

    # 2. All completed HF models
    for hp in hf_paths:
        if not hp.exists():
            continue
        r = json.loads(hp.read_text(encoding="utf-8"))
        meta = r["meta"]
        s_ff = r["summary"]["ffn_down"]
        s_ao = r["summary"]["attn_out"]
        total_ffn_neurons += int(s_ff["total_neurons"])
        total_ao_channels += int(s_ao["total_channels"])

        m_ao_q2_q3c, m_ao_q2_q3e, m_q4p_iq2, m_core_eb, m_core_wd, m_vm = [], [], [], [], [], []
        for lk, pv in sorted(r["probes"].items()):
            hv = pv["ffn_down_analysis"]["sink_capacity"].get("heldout_top256") or {}
            if "val_mean" in hv:
                m_vm.append(hv["val_mean"])
            pr = pv.get("ffn_down_pruning") or {}
            if pr:
                k0 = sorted(pr.keys(), key=lambda x: int(x.split("_")[1]))[0]
                m = pr[k0]["methods"]
                b_eb = m["flap_exact_bias_nonstock"]["overall_mse"]
                b_wd = m["wanda_struct"]["overall_mse"]
                pooled["prune_median_vs_flap_eb"].append(m["naive_median_bias_nonstock"]["overall_mse"] / b_eb)
                pooled["prune_zerosink_flap_vs_flap_eb"].append(m["flap_score_sbdwr_zerosink_stock"]["overall_mse"] / b_eb)
                if "sbdwr_core_zerosink_top4schur_stock" in m:
                    rc_eb = m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] / b_eb
                    rc_wd = m["sbdwr_core_zerosink_top4schur_stock"]["overall_mse"] / b_wd
                    pooled["prune_sbdwr_core_vs_flap_eb"].append(rc_eb)
                    pooled["prune_sbdwr_core_vs_wanda"].append(rc_wd)
                    m_core_eb.append(rc_eb)
                    m_core_wd.append(rc_wd)
            qf = pv.get("ffn_down_quant")
            if qf:
                for qn, key_p in (("IQ2_XXS", "quant_iq2_ffn_Q4permpack_vs_Q1"), ("IQ4_XS", "quant_iq4_ffn_Q4permpack_vs_Q1")):
                    if qn in qf["qtypes"] and "Q4_SBDWR_PermPack_H_stock" in qf["qtypes"][qn]:
                        qr = qf["qtypes"][qn]
                        rp = qr["Q4_SBDWR_PermPack_H_stock"]["overall_mse"] / qr["Q1_H_base_stock"]["overall_mse"]
                        pooled[key_p].append(rp)
                        if qn == "IQ2_XXS":
                            m_q4p_iq2.append(rp)
            qa = pv.get("attn_out_quant")
            if qa:
                if "IQ2_XXS" in qa["qtypes"]:
                    qr2 = qa["qtypes"]["IQ2_XXS"]
                    b2 = qr2["Q1_H_base_stock"]["overall_mse"]
                    pooled["quant_iq2_ao_Q2_vs_Q1"].append(qr2["Q2_Sigma_only_stock"]["overall_mse"] / b2)
                    pooled["quant_iq2_ao_Q3a_vs_Q1"].append(qr2["Q3a_Sigma_SinkContinuous_oracle"]["overall_mse"] / b2)
                    rc = qr2["Q3c_Sigma_SinkStockRequant_FullH"]["overall_mse"] / b2
                    pooled["quant_iq2_ao_Q3c_vs_Q1"].append(rc)
                    m_ao_q2_q3c.append(rc)
                    if "Q3d_NoPerm_InPlace_SinkBlock_FullH" in qr2:
                        pooled["quant_iq2_ao_Q3d_vs_Q1"].append(qr2["Q3d_NoPerm_InPlace_SinkBlock_FullH"]["overall_mse"] / b2)
                    if "Q3e_HeadAligned_GstockEco_FullH" in qr2:
                        re = qr2["Q3e_HeadAligned_GstockEco_FullH"]["overall_mse"] / b2
                        pooled["quant_iq2_ao_Q3e_vs_Q1"].append(re)
                        m_ao_q2_q3e.append(re)
                if "IQ4_XS" in qa["qtypes"]:
                    qr4 = qa["qtypes"]["IQ4_XS"]
                    b4 = qr4["Q1_H_base_stock"]["overall_mse"]
                    pooled["quant_iq4_ao_Q3a_vs_Q1"].append(qr4["Q3a_Sigma_SinkContinuous_oracle"]["overall_mse"] / b4)
                    if "Q3e_HeadAligned_GstockEco_FullH" in qr4:
                        pooled["quant_iq4_ao_Q3e_vs_Q1"].append(qr4["Q3e_HeadAligned_GstockEco_FullH"]["overall_mse"] / b4)

        models_table.append({
            "model": r["model_name"],
            "arch": meta["model_class"],
            "activation": meta["activation"],
            "has_linear_bias": bool(meta["has_ffn_down_bias"]),
            "layers_audited": int(meta["n_layer"]),
            "ffn_neurons": int(s_ff["total_neurons"]),
            "solid_zero_frac": s_ff["mean_solid_zero_frac"],
            "exact_zero_tok_gt90_frac": s_ff["mean_exact_zero_tok_gt90_frac"],
            "dead_var_1e2_frac": s_ff["mean_dead_var_rel_1e2_frac"],
            "rare_spec_blindspots": int(s_ff["total_rare_specialist_flap_blindspots"]),
            "ffn_val_alpha256_med": s_ff["median_probe_val_alpha256"],
            "ffn_val_mean_med": round(float(np.median(m_vm)), 4) if m_vm else None,
            "ao_val_alpha256_med": s_ao["median_probe_val_alpha256"],
            "prune_core_vs_flap_geomean": _paired_stats(m_core_eb).get("geo_mean") if m_core_eb else None,
            "prune_core_vs_wanda_geomean": _paired_stats(m_core_wd).get("geo_mean") if m_core_wd else None,
            "iq2_ao_Q3c_geomean": _paired_stats(m_ao_q2_q3c).get("geo_mean"),
            "iq2_ao_Q3e_geomean": _paired_stats(m_ao_q2_q3e).get("geo_mean") if m_ao_q2_q3e else None,
            "iq2_ffn_Q4permpack_geomean": _paired_stats(m_q4p_iq2).get("geo_mean"),
        })

    out = {
        "experiment": "E24_Nagi_SBDWR_CrossArch_Master_Synthesis",
        "n_models": len(models_table),
        "total_ffn_neurons_audited": total_ffn_neurons,
        "total_attn_out_channels_audited": total_ao_channels,
        "models_table": models_table,
        "pooled_paired_tests": {k: _paired_stats(v) for k, v in pooled.items()},
    }
    dst = REPO / "experiments/receipts/sbdwr_e24/master_synthesis.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
