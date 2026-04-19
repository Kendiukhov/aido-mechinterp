"""Phase 0b analyzer: VW edges vs raw attention under Phase 1 framework.

Compares value-weighted cosine edges (from Phase 0b extraction) against
raw attention edges (Phase 0a) and Spearman correlation under the
perturbation-first AUROC and TRRUST-AUROC frameworks. Paper result
for Geneformer V2-316M (Table S13): VW cosine underperforms raw
attention by Δ = −0.200 (p = 4.9e-39) and underperforms correlation
by Δ = −0.120 (p = 2.4e-14).

Inputs:  phase0/ (attention, corr, hvg, gene_features)
         phase0b/ (vw_edges, vw_edges_layer_mean)
         phase1/per_perturbation_auroc.parquet (has per-pert n_de labels)
Outputs: phase0b/vw_vs_raw_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import K562_H5AD, TRRUST_TSV
from phase1_trivial_baselines import welch_t_test, safe_auroc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--phase0_dir", default="phase0")
    p.add_argument("--phase0b_dir", default="phase0b")
    p.add_argument("--cell_line", default="k562")
    p.add_argument("--dataset_path", default=str(K562_H5AD))
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    attention = np.load(base / args.phase0_dir / "attention.npy")   # (L, H, n, n)
    corr = np.load(base / args.phase0_dir / "corr_spearman.npy")
    hvg = pd.read_csv(base / args.phase0_dir / "hvg_genes.tsv", sep="\t")
    vw_edges_layer_mean = np.load(base / args.phase0b_dir / "vw_edges_layer_mean.npy")  # (L, n, n)
    attn_layer_mean = attention.mean(axis=1)
    n_layers, n_hvg = attn_layer_mean.shape[:2]

    hvg_sym = hvg["gene"].str.upper().to_numpy()
    hvg_set = {g: i for i, g in enumerate(hvg_sym)}

    # --- Reload DE labels (same as phase4_ablation.load_de_labels_for_perts) ---
    from phase4_ablation import load_de_labels_for_perts
    args_for_labels = argparse.Namespace(dataset_path=args.dataset_path,
                                          cell_line=args.cell_line)
    de_labels = load_de_labels_for_perts(args_for_labels, hvg)
    print(f"[phase0b-analyze] {len(de_labels)} perturbations with DE labels")

    # --- Per-pert AUROC for each (layer, scorer) ---
    records = []
    for p, (y_true, src, cand) in de_labels.items():
        for L in range(n_layers):
            records.append({"pert": p, "layer": L, "scorer": "attention",
                            "auroc": safe_auroc(y_true, attn_layer_mean[L, src, cand])})
            records.append({"pert": p, "layer": L, "scorer": "vw_cosine",
                            "auroc": safe_auroc(y_true, vw_edges_layer_mean[L, src, cand])})
        records.append({"pert": p, "layer": -1, "scorer": "correlation",
                        "auroc": safe_auroc(y_true, corr[src, cand])})
    df = pd.DataFrame(records)
    df.to_parquet(out / "per_perturbation_auroc.parquet")

    # --- Layer-mean AUROC per scorer ---
    layer_stats = (df[df["scorer"].isin(["attention", "vw_cosine"])]
                   .groupby(["scorer", "layer"])["auroc"]
                   .agg(["mean", "median", "std", "count"])
                   .reset_index())
    layer_stats.to_csv(out / "layer_profile_attn_vs_vw.tsv", sep="\t", index=False)

    best_attn_L = int(df[df["scorer"] == "attention"].groupby("layer")["auroc"].mean().idxmax())
    best_vw_L = int(df[df["scorer"] == "vw_cosine"].groupby("layer")["auroc"].mean().idxmax())
    print(f"[phase0b-analyze] best attention layer: L{best_attn_L}; "
          f"best VW layer: L{best_vw_L}")

    # --- Paired Wilcoxon per-pert between best layers ---
    attn_per_pert = (df[(df["scorer"] == "attention") & (df["layer"] == best_attn_L)]
                     .set_index("pert")["auroc"])
    vw_per_pert = (df[(df["scorer"] == "vw_cosine") & (df["layer"] == best_vw_L)]
                   .set_index("pert")["auroc"])
    corr_per_pert = df[df["scorer"] == "correlation"].set_index("pert")["auroc"]

    common = attn_per_pert.index.intersection(vw_per_pert.index).intersection(corr_per_pert.index)
    a_v = attn_per_pert.loc[common].to_numpy()
    v_v = vw_per_pert.loc[common].to_numpy()
    c_v = corr_per_pert.loc[common].to_numpy()

    def wilc(x, y, label):
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5:
            return {"label": label, "n": int(ok.sum()), "delta": None, "p": None}
        res = stats.wilcoxon(x[ok], y[ok], zero_method="zsplit", alternative="two-sided")
        return {"label": label, "n": int(ok.sum()),
                "mean_x": float(np.nanmean(x)), "mean_y": float(np.nanmean(y)),
                "delta": float(np.nanmean(x) - np.nanmean(y)),
                "p": float(res.pvalue)}

    # --- Global AUROC on TRRUST (all pairs) ---
    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    trrust_pairs = set(zip(trrust["tf"], trrust["target"]))
    M = np.zeros((n_hvg, n_hvg), dtype=np.uint8)
    for tf, tgt in trrust_pairs:
        if tf in hvg_set and tgt in hvg_set:
            M[hvg_set[tf], hvg_set[tgt]] = 1
    y = M.flatten()
    global_trrust = {}
    if y.sum() > 0:
        global_trrust["attention_best_layer"] = {
            "layer": best_attn_L,
            "auroc": float(roc_auc_score(y, attn_layer_mean[best_attn_L].flatten())),
        }
        global_trrust["vw_best_layer"] = {
            "layer": best_vw_L,
            "auroc": float(roc_auc_score(y, vw_edges_layer_mean[best_vw_L].flatten())),
        }
        global_trrust["correlation"] = {
            "auroc": float(roc_auc_score(y, corr.flatten())),
        }

    summary = {
        "n_perts_evaluated": int(len(common)),
        "best_attention_layer": best_attn_L,
        "best_vw_layer": best_vw_L,
        "per_pert_mean_auroc": {
            "attention_best_layer": float(np.nanmean(a_v)),
            "vw_best_layer": float(np.nanmean(v_v)),
            "correlation": float(np.nanmean(c_v)),
        },
        "paired_wilcoxon_best_layer": {
            "attention_vs_vw": wilc(a_v, v_v, "attention - vw"),
            "vw_vs_correlation": wilc(v_v, c_v, "vw - correlation"),
            "attention_vs_correlation": wilc(a_v, c_v, "attention - correlation"),
        },
        "global_trrust_auroc": global_trrust,
    }
    with open(out / "vw_vs_raw_report.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
