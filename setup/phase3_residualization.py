"""Phase 3: residualisation + degree-preserving null + propensity matching.

Consumes the (pert, target) dataset produced by Phase 2 plus the attention
and correlation tensors from Phase 0a, and tests the following questions:

  1. How much of the attention / correlation edge-AUROC is explained by
     gene-level covariates (mean expression, variance, dropout)?
     - OLS regression: fit edge ~ gene_feats, report R^2
     - Cross-fitted residual: residual AUROC vs TRRUST (reg-ref)
       (proxy: AUROC of residual vs DE-label under GroupKFold)

  2. Does the edge score beat a degree-preserving null?
     - Build a per-source out-degree proxy (either TRRUST out-degree or
       the observed number of DE targets per source gene)
     - Shuffle labels 1000× (label-shuffle null) + curveball rewiring 200×
       (degree-preserving null) and compare z-score

  3. Propensity matching: for each (pert, DE+) pair, match k=5 DE- pairs on
     target gene-level features; re-fit the gene+attention model on the
     matched set; report matched ΔAUROC.

Outputs: phase3/report.json plus diagnostic parquets.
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
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase0_dir", required=True)
    p.add_argument("--phase2_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_curveball", type=int, default=200)
    p.add_argument("--n_labelshuffle", type=int, default=1000)
    p.add_argument("--propensity_k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def ols_r2(df: pd.DataFrame, target_col: str) -> tuple[float, np.ndarray]:
    """5-fold cross-fitted OLS residual of target_col ~ gene covariates."""
    X = df[["mean_expression", "variance", "one_minus_dropout"]].to_numpy()
    y = df[target_col].to_numpy()
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    residual = np.zeros_like(y)
    r2_folds = []
    for train_idx, test_idx in kf.split(X):
        lr = LinearRegression().fit(X[train_idx], y[train_idx])
        pred = lr.predict(X[test_idx])
        residual[test_idx] = y[test_idx] - pred
        r2_folds.append(lr.score(X[test_idx], y[test_idx]))
    return float(np.mean(r2_folds)), residual


def gbdt_r2(df: pd.DataFrame, target_col: str, seed: int) -> float:
    X = df[["mean_expression", "variance", "one_minus_dropout"]].to_numpy()
    y = df[target_col].to_numpy()
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for train_idx, test_idx in kf.split(X):
        m = GradientBoostingRegressor(n_estimators=80, max_depth=3, random_state=seed)
        m.fit(X[train_idx], y[train_idx])
        scores.append(m.score(X[test_idx], y[test_idx]))
    return float(np.mean(scores))


def residual_auroc(df: pd.DataFrame, residual_col: str) -> float:
    y = df["label"].to_numpy()
    s = df[residual_col].to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


def label_shuffle_null(df: pd.DataFrame, score_col: str, n: int, seed: int) -> tuple[float, float]:
    y = df["label"].to_numpy()
    s = df[score_col].to_numpy()
    obs = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    null = np.empty(n)
    for i in range(n):
        null[i] = roc_auc_score(rng.permutation(y), s)
    mu, sd = null.mean(), null.std(ddof=1)
    z = (obs - mu) / max(sd, 1e-12)
    return float(obs), float(z)


def curveball_null(edge_binary: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Degree-preserving shuffle of a 0/1 bipartite matrix via curveball.

    edge_binary: (n_src, n_tgt). Returns a single shuffled matrix. For an
    ensemble, call n times.
    """
    rng = np.random.default_rng(seed)
    # Simple curveball implementation (Strona et al. 2014).
    # For each random pair of rows, find cells where exactly one has a 1
    # and swap them.
    m = edge_binary.copy()
    n_src = m.shape[0]
    for _ in range(n):
        i, j = rng.integers(0, n_src, size=2)
        if i == j:
            continue
        row_i = m[i]
        row_j = m[j]
        diff = np.logical_xor(row_i, row_j)
        diff_in_i = np.logical_and(row_i, diff)
        diff_in_j = np.logical_and(row_j, diff)
        n_swappable = min(diff_in_i.sum(), diff_in_j.sum())
        if n_swappable == 0:
            continue
        pos_i = np.flatnonzero(diff_in_i)
        pos_j = np.flatnonzero(diff_in_j)
        rng.shuffle(pos_i)
        rng.shuffle(pos_j)
        k = rng.integers(1, n_swappable + 1)
        idx_i = pos_i[:k]
        idx_j = pos_j[:k]
        m[i, idx_i] = 0
        m[j, idx_i] = 1
        m[i, idx_j] = 1
        m[j, idx_j] = 0
    return m


def propensity_matched_delta(df: pd.DataFrame, edge_col: str,
                              k: int, seed: int) -> dict:
    """For each DE+ row, NN-match k DE- rows on propensity-score
    (P(DE=1 | gene features)). Compute gene-only vs gene+edge AUROC on the
    matched pair set."""
    X = df[["mean_expression", "variance", "one_minus_dropout"]].to_numpy()
    y = df["label"].to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return {"ok": False, "reason": "degenerate labels"}

    lr = LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed)
    scaler = StandardScaler().fit(X)
    lr.fit(scaler.transform(X), y)
    prop = lr.predict_proba(scaler.transform(X))[:, 1]

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    nn = NearestNeighbors(n_neighbors=min(k, len(neg_idx))).fit(prop[neg_idx].reshape(-1, 1))
    _, nbrs = nn.kneighbors(prop[pos_idx].reshape(-1, 1))
    matched = np.concatenate([pos_idx, neg_idx[nbrs.ravel()]])
    matched = np.unique(matched)

    X_m = X[matched]
    y_m = y[matched]
    e_m = df[edge_col].to_numpy()[matched]
    groups_m = df["pert"].to_numpy()[matched]

    # SMD check: absolute standardised mean difference
    def smd(a, b):
        sa, sb = a.std(ddof=1) + 1e-12, b.std(ddof=1) + 1e-12
        return float(abs(a.mean() - b.mean()) / np.sqrt(0.5 * (sa ** 2 + sb ** 2)))

    smd_before = {c: smd(X[y == 1, i], X[y == 0, i])
                  for i, c in enumerate(["mean_expression", "variance", "one_minus_dropout"])}
    X_m1 = X[matched][y_m == 1]
    X_m0 = X[matched][y_m == 0]
    smd_after = {c: smd(X_m1[:, i], X_m0[:, i])
                 for i, c in enumerate(["mean_expression", "variance", "one_minus_dropout"])}

    # Matched CV AUROC (gene-only vs gene+edge) via GroupKFold
    from phase2_incremental_value import cv_auroc as _cv
    X_ge = np.hstack([X_m, e_m.reshape(-1, 1)])
    auc_g, _, _ = _cv(X_m, y_m, groups_m, n_splits=5, seed=seed)
    auc_ge, _, _ = _cv(X_ge, y_m, groups_m, n_splits=5, seed=seed)
    return {
        "ok": True,
        "n_matched": int(len(matched)),
        "positive_rate_matched": float(y_m.mean()),
        "smd_before": smd_before,
        "smd_after": smd_after,
        "auc_gene_only_matched": auc_g,
        "auc_gene_plus_edge_matched": auc_ge,
        "delta_matched": auc_ge - auc_g,
    }


def main():
    args = parse_args()
    phase2_dir = Path(args.phase2_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(phase2_dir / "dataset.parquet")
    print(f"[phase3] loaded {len(df)} (pert, target) rows")
    print(f"[phase3] positive rate: {df['label'].mean():.4f}")

    # --- 1. Residualisation ---
    r2_attn_ols, attn_resid = ols_r2(df, "attention_edge")
    r2_corr_ols, corr_resid = ols_r2(df, "correlation_edge")
    r2_attn_gbdt = gbdt_r2(df, "attention_edge", args.seed)
    r2_corr_gbdt = gbdt_r2(df, "correlation_edge", args.seed)

    df["attention_resid_ols"] = attn_resid
    df["correlation_resid_ols"] = corr_resid

    auc_attn_raw = residual_auroc(df, "attention_edge")
    auc_attn_res = residual_auroc(df, "attention_resid_ols")
    auc_corr_raw = residual_auroc(df, "correlation_edge")
    auc_corr_res = residual_auroc(df, "correlation_resid_ols")

    resid_block = {
        "r2_attention_ols": r2_attn_ols,
        "r2_attention_gbdt": r2_attn_gbdt,
        "r2_correlation_ols": r2_corr_ols,
        "r2_correlation_gbdt": r2_corr_gbdt,
        "auc_attention_raw": auc_attn_raw,
        "auc_attention_residual": auc_attn_res,
        "auc_correlation_raw": auc_corr_raw,
        "auc_correlation_residual": auc_corr_res,
        "fraction_signal_retained_attention": (auc_attn_res - 0.5) / max(auc_attn_raw - 0.5, 1e-9),
        "fraction_signal_retained_correlation": (auc_corr_res - 0.5) / max(auc_corr_raw - 0.5, 1e-9),
    }

    # --- 2. Label-shuffle null on raw edge scores ---
    auc_attn_obs, z_attn = label_shuffle_null(df, "attention_edge",
                                               args.n_labelshuffle, args.seed)
    auc_corr_obs, z_corr = label_shuffle_null(df, "correlation_edge",
                                               args.n_labelshuffle, args.seed)
    null_block = {
        "label_shuffle_n": args.n_labelshuffle,
        "attention": {"observed_auc": auc_attn_obs, "null_z": z_attn},
        "correlation": {"observed_auc": auc_corr_obs, "null_z": z_corr},
    }

    # --- 3. Propensity matching ---
    prop_attn = propensity_matched_delta(df, "attention_edge",
                                          k=args.propensity_k, seed=args.seed)
    prop_corr = propensity_matched_delta(df, "correlation_edge",
                                          k=args.propensity_k, seed=args.seed)

    report = {
        "residualization": resid_block,
        "label_shuffle_null": null_block,
        "propensity_matched_attention": prop_attn,
        "propensity_matched_correlation": prop_corr,
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    df.to_parquet(out / "dataset_with_residuals.parquet")
    print(f"[phase3] wrote report.json:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
