"""Phase 2: Conditional incremental-value testing (K562).

Builds a (perturbation, HVG target) dataset with:
    target gene-level features (mean_expression, variance, 1-dropout)
    attention edge from perturbed source gene to target (primary layer)
    correlation edge on same cells
    binary label: target is DE under the perturbation (Welch t, LFC>0.5, BH)

Fits three logistic-regression classifiers under 5-fold GroupKFold grouped
by perturbation and reports cross-validated AUROC:
    gene-only:        {mean, var, 1-dropout}
    gene+attention:   {mean, var, 1-dropout, attention_edge}
    gene+correlation: {mean, var, 1-dropout, correlation_edge}

Key metric: ΔAUROC = (gene+edge) − (gene-only). Paper result on
Geneformer V2-316M: ΔAUROC_attention ≈ −0.0004 [−0.001, 0.000], null.

Outputs:
    phase2/dataset.parquet            (pert, target, features, label)
    phase2/summary.json               cross-validated AUROC table
    phase2/cv_predictions.npz         per-fold predicted probs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import K562_H5AD
from phase1_trivial_baselines import welch_t_test, safe_auroc  # noqa
from pathlib import Path as _Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase0_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--primary_layer", type=int, required=True,
                   help="Analysis layer (the layer whose attention edges are tested)")
    p.add_argument("--dataset_path", default=str(K562_H5AD),
                   help="h5ad with perturbation data (default: Replogle K562)")
    p.add_argument("--cell_line", default="k562")
    p.add_argument("--lfc_threshold", type=float, default=0.5)
    p.add_argument("--de_alpha", type=float, default=0.05)
    p.add_argument("--min_de_targets", type=int, default=5)
    p.add_argument("--min_pert_cells", type=int, default=20)
    p.add_argument("--max_perturbations", type=int, default=None)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap_n", type=int, default=200)
    return p.parse_args()


def build_dataset(args, attention, corr, hvg, gene_feat, ctrl_expr) -> pd.DataFrame:
    """Build the long-form (pert, target) dataset."""
    n_layers, n_heads, n_hvg, _ = attention.shape
    attn_layer_mean = attention.mean(axis=1)  # (L, n_hvg, n_hvg)
    attn_primary = attn_layer_mean[args.primary_layer]  # (n_hvg, n_hvg)

    hvg_symbols = hvg["gene"].str.upper().to_numpy()
    hvg_set = {g: i for i, g in enumerate(hvg_symbols)}

    dataset_path = _Path(args.dataset_path)
    print(f"[phase2] loading h5ad {dataset_path}")
    a = sc.read_h5ad(dataset_path, backed="r")
    obs = a.obs.copy()

    if "cell_line" in obs.columns:
        line_mask = obs["cell_line"].astype(str).str.lower() == args.cell_line.lower()
    else:
        line_mask = np.ones(len(obs), dtype=bool)
    obs_line = obs.loc[line_mask.values].copy()
    obs_line["row_idx"] = np.where(line_mask.values)[0]

    pert_counts = obs_line.groupby("gene").size()
    pert_counts = pert_counts[pert_counts >= args.min_pert_cells]
    if "non-targeting" in pert_counts.index:
        pert_counts = pert_counts.drop("non-targeting")

    pert_to_hvg = {}
    for g in pert_counts.index:
        gu = str(g).upper()
        if gu in hvg_set:
            pert_to_hvg[g] = hvg_set[gu]
    if args.max_perturbations is not None:
        pert_to_hvg = {k: pert_to_hvg[k] for k in list(pert_to_hvg.keys())[:args.max_perturbations]}
    print(f"[phase2] building dataset for {len(pert_to_hvg)} perturbations")

    # Source-gene mapping from HVG symbols to source h5ad var positions
    var_upper = np.char.upper(a.var_names.to_numpy().astype(str))
    src_pos = np.array([np.where(var_upper == g)[0][0] if np.any(var_upper == g) else -1
                        for g in hvg_symbols], dtype=np.int64)
    present = src_pos >= 0
    src_pos_present = src_pos[present]
    hvg_pos_present = np.where(present)[0]

    # Controls
    ctrl_obs = obs_line[obs_line["gene"].astype(str) == "non-targeting"]
    ctrl_row_idx = ctrl_obs["row_idx"].to_numpy()
    if len(ctrl_row_idx) > 5000:
        rng = np.random.default_rng(0)
        ctrl_row_idx = rng.choice(ctrl_row_idx, size=5000, replace=False)
        ctrl_row_idx.sort()

    ctrl_slice = a[ctrl_row_idx].to_memory()
    Xc = ctrl_slice.X
    if hasattr(Xc, "toarray"):
        Xc = Xc.toarray()
    Xc = Xc.astype(np.float32)
    total = Xc.sum(axis=1, keepdims=True).clip(min=1)
    Xc = np.log1p(Xc / total * 1e4)
    Xc_hvg = np.zeros((Xc.shape[0], n_hvg), dtype=np.float32)
    Xc_hvg[:, hvg_pos_present] = Xc[:, src_pos_present]
    del Xc

    mean_tgt = gene_feat["mean_expression"].to_numpy()
    var_tgt = gene_feat["variance"].to_numpy()
    drop_tgt = gene_feat["one_minus_dropout"].to_numpy()

    records_pert, records_tgt, records_src = [], [], []
    records_label, records_mean, records_var, records_drop = [], [], [], []
    records_attn, records_corr = [], []

    t0 = time.time()
    for idx, (pert_name, g_hvg) in enumerate(pert_to_hvg.items()):
        pert_rows = obs_line[obs_line["gene"].astype(str) == pert_name]["row_idx"].to_numpy()
        if len(pert_rows) < args.min_pert_cells:
            continue
        if len(pert_rows) > 500:
            rng = np.random.default_rng(idx)
            pert_rows = rng.choice(pert_rows, size=500, replace=False)
            pert_rows.sort()
        pslice = a[pert_rows].to_memory()
        Xp = pslice.X
        if hasattr(Xp, "toarray"):
            Xp = Xp.toarray()
        Xp = Xp.astype(np.float32)
        total = Xp.sum(axis=1, keepdims=True).clip(min=1)
        Xp = np.log1p(Xp / total * 1e4)
        Xp_hvg = np.zeros((Xp.shape[0], n_hvg), dtype=np.float32)
        Xp_hvg[:, hvg_pos_present] = Xp[:, src_pos_present]

        pvals, lfcs = welch_t_test(Xc_hvg, Xp_hvg)
        _, padj, _, _ = multipletests(pvals, alpha=args.de_alpha, method="fdr_bh")
        de_mask = (padj < args.de_alpha) & (np.abs(lfcs) > args.lfc_threshold)
        de_mask[g_hvg] = False
        if de_mask.sum() < args.min_de_targets:
            continue

        for t in range(n_hvg):
            if t == g_hvg:
                continue
            records_pert.append(pert_name)
            records_src.append(g_hvg)
            records_tgt.append(t)
            records_label.append(int(de_mask[t]))
            records_mean.append(float(mean_tgt[t]))
            records_var.append(float(var_tgt[t]))
            records_drop.append(float(drop_tgt[t]))
            records_attn.append(float(attn_primary[g_hvg, t]))
            records_corr.append(float(corr[g_hvg, t]))

        if (idx + 1) % 20 == 0:
            print(f"[phase2]   {idx+1}/{len(pert_to_hvg)} perts, rows={len(records_pert)}, "
                  f"elapsed={time.time()-t0:.0f}s")

    a.file.close()
    df = pd.DataFrame({
        "pert": records_pert, "src_hvg": records_src, "tgt_hvg": records_tgt,
        "label": records_label, "mean_expression": records_mean,
        "variance": records_var, "one_minus_dropout": records_drop,
        "attention_edge": records_attn, "correlation_edge": records_corr,
    })
    print(f"[phase2] built dataset: {len(df)} rows, {df['pert'].nunique()} perts, "
          f"positive rate = {df['label'].mean():.4f}")
    return df


def cv_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
             n_splits: int, seed: int) -> tuple[float, float, np.ndarray]:
    """Return (mean AUROC across folds, AUPRC, per-fold predicted probs flat)."""
    gkf = GroupKFold(n_splits=n_splits)
    aurocs, auprcs = [], []
    preds_flat = np.full(len(y), np.nan, dtype=np.float64)
    for train_idx, test_idx in gkf.split(X, y, groups):
        if y[train_idx].sum() == 0 or y[test_idx].sum() == 0:
            continue
        scaler = StandardScaler().fit(X[train_idx])
        lr = LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed)
        lr.fit(scaler.transform(X[train_idx]), y[train_idx])
        proba = lr.predict_proba(scaler.transform(X[test_idx]))[:, 1]
        preds_flat[test_idx] = proba
        aurocs.append(roc_auc_score(y[test_idx], proba))
        auprcs.append(average_precision_score(y[test_idx], proba))
    return float(np.mean(aurocs)), float(np.mean(auprcs)), preds_flat


def bootstrap_delta(preds_a: np.ndarray, preds_b: np.ndarray, labels: np.ndarray,
                    groups: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """Per-perturbation-level bootstrap of AUROC(a) - AUROC(b)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        rows = np.concatenate([np.where(groups == g)[0] for g in sampled])
        y_s = labels[rows]
        if y_s.sum() == 0 or y_s.sum() == len(y_s):
            continue
        pa = preds_a[rows]
        pb = preds_b[rows]
        ok_a = np.isfinite(pa); ok_b = np.isfinite(pb)
        if ok_a.sum() < 10 or ok_b.sum() < 10:
            continue
        try:
            da = roc_auc_score(y_s[ok_a], pa[ok_a]) - roc_auc_score(y_s[ok_b], pb[ok_b])
            deltas.append(da)
        except ValueError:
            continue
    deltas = np.asarray(deltas)
    if len(deltas) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def main():
    args = parse_args()
    phase0 = Path(args.phase0_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    attention = np.load(phase0 / "attention.npy")
    corr = np.load(phase0 / "corr_spearman.npy")
    ctrl_expr = np.load(phase0 / "ctrl_expression.npy")
    hvg = pd.read_csv(phase0 / "hvg_genes.tsv", sep="\t")
    gene_feat = pd.read_parquet(phase0 / "gene_features.parquet")
    print(f"[phase2] attention: {attention.shape}; primary_layer={args.primary_layer}")

    df = build_dataset(args, attention, corr, hvg, gene_feat, ctrl_expr)
    df.to_parquet(out / "dataset.parquet")

    # ---- CV models ----
    groups = df["pert"].to_numpy()
    y = df["label"].to_numpy().astype(int)
    X_gene = df[["mean_expression", "variance", "one_minus_dropout"]].to_numpy()
    X_gene_attn = df[["mean_expression", "variance", "one_minus_dropout", "attention_edge"]].to_numpy()
    X_gene_corr = df[["mean_expression", "variance", "one_minus_dropout", "correlation_edge"]].to_numpy()
    X_attn_only = df[["attention_edge"]].to_numpy()
    X_corr_only = df[["correlation_edge"]].to_numpy()

    print(f"[phase2] running {args.n_splits}-fold GroupKFold logistic regression ...")
    t0 = time.time()
    auc_g, ap_g, pred_g = cv_auroc(X_gene, y, groups, args.n_splits, args.seed)
    auc_ga, ap_ga, pred_ga = cv_auroc(X_gene_attn, y, groups, args.n_splits, args.seed)
    auc_gc, ap_gc, pred_gc = cv_auroc(X_gene_corr, y, groups, args.n_splits, args.seed)
    auc_a, ap_a, pred_a = cv_auroc(X_attn_only, y, groups, args.n_splits, args.seed)
    auc_c, ap_c, pred_c = cv_auroc(X_corr_only, y, groups, args.n_splits, args.seed)
    print(f"[phase2] CV done in {time.time()-t0:.0f}s")

    lo_ga, hi_ga = bootstrap_delta(pred_ga, pred_g, y, groups, args.bootstrap_n, args.seed)
    lo_gc, hi_gc = bootstrap_delta(pred_gc, pred_g, y, groups, args.bootstrap_n, args.seed)

    summary = {
        "n_rows": int(len(df)),
        "n_perturbations": int(df["pert"].nunique()),
        "positive_rate": float(y.mean()),
        "primary_layer": args.primary_layer,
        "cv_auroc": {
            "gene_only": auc_g, "gene_plus_attention": auc_ga,
            "gene_plus_correlation": auc_gc,
            "attention_only": auc_a, "correlation_only": auc_c,
        },
        "cv_auprc": {
            "gene_only": ap_g, "gene_plus_attention": ap_ga,
            "gene_plus_correlation": ap_gc,
            "attention_only": ap_a, "correlation_only": ap_c,
        },
        "delta_auroc_gene_plus_attention": {
            "point": auc_ga - auc_g, "ci_95": [lo_ga, hi_ga]
        },
        "delta_auroc_gene_plus_correlation": {
            "point": auc_gc - auc_g, "ci_95": [lo_gc, hi_gc]
        },
    }
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    np.savez(out / "cv_predictions.npz", pred_gene=pred_g, pred_gene_attn=pred_ga,
             pred_gene_corr=pred_gc, pred_attn=pred_a, pred_corr=pred_c, labels=y,
             groups=groups)
    print(f"[phase2] summary:")
    print(json.dumps(summary, indent=2))
    print(f"[phase2] DONE -> {out}")


if __name__ == "__main__":
    main()
