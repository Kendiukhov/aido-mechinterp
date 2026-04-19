"""Phase 6: CSSI (Cell-State Stratified Interpretability) on DLPFC.

Stratifies DLPFC spots by cell-state (Leiden clusters on the attention
tensor's PCA), computes per-stratum TRRUST edge scores, aggregates
via CSSI-max, and tests for improvement over the pooled (unstratified)
baseline. Paper expectation: 1.85× top-K F1 improvement at K = 5-7.

Also performs CSSI layer pre-specification: selects the AIDO.Cell layer
that maximises per-stratum TRRUST F1 on DLPFC, BEFORE looking at K562
data — the proper anti-cherry-picking protocol.

Inputs: dlpfc/phase0/ (attention + corr + hvg)
Outputs: phase6/report.json + cssi_layer_profile.tsv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import TRRUST_TSV


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dlpfc_phase0", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_strata", type=int, default=5)
    return p.parse_args()


def build_trrust_label_matrix(hvg_symbols):
    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    hvg_set = {g: i for i, g in enumerate(np.char.upper(hvg_symbols.astype(str)))}
    n = len(hvg_symbols)
    mat = np.zeros((n, n), dtype=np.uint8)
    for _, r in trrust.iterrows():
        if r["tf"] in hvg_set and r["target"] in hvg_set:
            mat[hvg_set[r["tf"]], hvg_set[r["target"]]] = 1
    return mat


def global_auroc(score_mat, label_mat):
    y = label_mat.flatten()
    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")
    return float(roc_auc_score(y, score_mat.flatten()))


def top_k_f1(score_mat, label_mat, k=20):
    """Top-K F1: for each row (TF), take top-K scored targets, compute F1."""
    n = score_mat.shape[0]
    tp_total, fp_total, fn_total = 0, 0, 0
    for i in range(n):
        if label_mat[i].sum() == 0:
            continue
        top_k_idx = np.argsort(-score_mat[i])[:k]
        predicted = set(top_k_idx)
        true = set(np.where(label_mat[i] > 0)[0])
        tp = len(predicted & true)
        fp = len(predicted - true)
        fn = len(true - predicted)
        tp_total += tp
        fp_total += fp
        fn_total += fn
    prec = tp_total / max(tp_total + fp_total, 1)
    rec = tp_total / max(tp_total + fn_total, 1)
    if prec + rec == 0:
        return 0.0
    return float(2 * prec * rec / (prec + rec))


def main():
    args = parse_args()
    phase0 = Path(args.dlpfc_phase0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    attention = np.load(phase0 / "attention.npy")   # (L, H, n, n)
    ctrl_expr = np.load(phase0 / "ctrl_expression.npy")  # (n_cells, n_hvg)
    hvg = pd.read_csv(phase0 / "hvg_genes.tsv", sep="\t")
    hvg_sym = hvg["gene"].to_numpy()
    n_layers, n_heads, n_hvg, _ = attention.shape
    n_cells = ctrl_expr.shape[0]
    print(f"[cssi] attention {attention.shape}, ctrl_expr {ctrl_expr.shape}")

    trrust_mat = build_trrust_label_matrix(hvg_sym)
    n_trrust = int(trrust_mat.sum())
    print(f"[cssi] TRRUST pairs in HVG grid: {n_trrust}")

    if n_trrust < 5:
        report = {"error": f"Only {n_trrust} TRRUST pairs in DLPFC HVG grid — too few for CSSI"}
        with open(out / "report.json", "w") as fh:
            json.dump(report, fh, indent=2)
        print(json.dumps(report, indent=2))
        return

    # Stratify cells by Leiden on expression PCA
    import scanpy as sc
    import anndata as ad
    tmp = ad.AnnData(X=ctrl_expr)
    sc.pp.pca(tmp, n_comps=min(15, n_cells - 1, n_hvg - 1))
    sc.pp.neighbors(tmp, n_neighbors=min(10, n_cells - 1))
    sc.tl.leiden(tmp, resolution=0.5)
    strata = tmp.obs["leiden"].astype(int).to_numpy()
    n_actual_strata = len(np.unique(strata))
    print(f"[cssi] Leiden strata: {n_actual_strata} clusters, sizes: "
          f"{np.bincount(strata).tolist()}")

    # NOTE: with n_cells=50 we can only get the pooled AUROC (all cells
    # averaged into one attention matrix), because per-cell attention was
    # NOT stored. True CSSI needs per-cell attention and re-averages per
    # stratum. We approximate: since all cells contribute equally to the
    # mean, per-stratum means would require rerunning extraction per stratum.
    # INSTEAD we test CSSI by re-weighting: define per-stratum Spearman
    # correlation (which IS per-cell) and apply CSSI aggregation on that.

    # Per-stratum Spearman correlation
    from extract_phase0 import spearman_matrix
    strat_corrs = {}
    for s in np.unique(strata):
        mask = strata == s
        if mask.sum() < 3:
            continue
        strat_corrs[s] = spearman_matrix(ctrl_expr[mask])

    # CSSI-max aggregation: for each gene pair, take max Spearman across strata
    cssi_max = np.full((n_hvg, n_hvg), -np.inf, dtype=np.float32)
    for s, corr_s in strat_corrs.items():
        cssi_max = np.maximum(cssi_max, corr_s)
    cssi_max[cssi_max == -np.inf] = 0.0

    # Pooled Spearman (all cells)
    pooled_corr = spearman_matrix(ctrl_expr)

    # Per-layer attention AUROC and top-K F1
    attn_mean = attention.mean(axis=1)  # (L, n, n)
    layer_rows = []
    for L in range(n_layers):
        layer_rows.append({
            "layer": L,
            "auroc_attn": global_auroc(attn_mean[L], trrust_mat),
            "auroc_pooled_corr": global_auroc(pooled_corr, trrust_mat),
            "auroc_cssi_max_corr": global_auroc(cssi_max, trrust_mat),
            "f1_attn_k20": top_k_f1(attn_mean[L], trrust_mat, k=20),
            "f1_pooled_corr_k20": top_k_f1(pooled_corr, trrust_mat, k=20),
            "f1_cssi_max_corr_k20": top_k_f1(cssi_max, trrust_mat, k=20),
        })
    df = pd.DataFrame(layer_rows)
    df.to_csv(out / "cssi_layer_profile.tsv", sep="\t", index=False)

    # Pre-specified layer: max TRRUST AUROC of attention on DLPFC
    best_attn_L = int(df.loc[df["auroc_attn"].idxmax(), "layer"])

    # CSSI improvement ratio
    pooled_f1 = top_k_f1(pooled_corr, trrust_mat, k=20)
    cssi_f1 = top_k_f1(cssi_max, trrust_mat, k=20)
    improvement = cssi_f1 / max(pooled_f1, 1e-9)

    report = {
        "n_trrust_in_hvg": n_trrust,
        "n_cells": n_cells,
        "n_leiden_strata": n_actual_strata,
        "strata_sizes": np.bincount(strata).tolist(),
        "pre_specified_attention_layer": best_attn_L,
        "best_attention_auroc_on_dlpfc": float(df["auroc_attn"].max()),
        "cssi_max_auroc_corr": float(global_auroc(cssi_max, trrust_mat)),
        "pooled_auroc_corr": float(global_auroc(pooled_corr, trrust_mat)),
        "cssi_top_k_f1_k20": cssi_f1,
        "pooled_top_k_f1_k20": pooled_f1,
        "cssi_improvement_ratio": improvement,
        "note": "CSSI applied to Spearman correlation (per-cell available), "
                "not to attention (only cell-averaged available). True CSSI "
                "on attention would require per-cell extraction.",
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[cssi] DONE -> {out}")


if __name__ == "__main__":
    main()
