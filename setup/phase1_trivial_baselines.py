"""Phase 1: trivial-baseline comparison on Replogle K562.

Consumes Phase 0a outputs + reads perturbation cells from the K562 h5ad to
call differentially-expressed (DE) targets per perturbation, then compares:
  - attention edge (per-layer AUROC, layer-max, layer-mean)
  - Spearman correlation edge on same cells
  - gene-level baselines: variance, mean expression, (1 - dropout), TF out-deg

For each (perturbation g, HVG target t) pair, computes AUROC of the edge
score vs DE-positive/negative labels. Per-perturbation AUROCs are aggregated
across all perturbations-in-HVG-set; Wilcoxon signed-rank paired tests
compare each pair of score types.

Outputs under runs/attention-grn/phase1/:
    per_perturbation_auroc.parquet      # long-form (pert, layer, scorer, auroc, n)
    summary.json                        # headline comparisons
    attention_layer_profile.tsv         # mean AUROC by layer (attention only)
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
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import K562_H5AD
from pathlib import Path as _Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase0_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset_path", default=str(K562_H5AD),
                   help="h5ad with perturbation data (default: Replogle K562)")
    p.add_argument("--cell_line", default="k562")
    p.add_argument("--lfc_threshold", type=float, default=0.5)
    p.add_argument("--de_alpha", type=float, default=0.05)
    p.add_argument("--min_de_targets", type=int, default=5)
    p.add_argument("--min_pert_cells", type=int, default=20)
    p.add_argument("--max_perturbations", type=int, default=None,
                   help="Hard cap on perturbations evaluated (for smoke-testing)")
    return p.parse_args()


def welch_t_test(X_ctrl: np.ndarray, X_pert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Welch's t across columns of (n_ctrl, n_genes) vs (n_pert, n_genes).
    Returns (pvals, log1p_fold_changes). Treats inputs as log1p-normalised values."""
    n_c = X_ctrl.shape[0]
    n_p = X_pert.shape[0]
    mean_c = X_ctrl.mean(axis=0)
    mean_p = X_pert.mean(axis=0)
    lfcs = mean_p - mean_c                                  # in log-space already
    var_c = X_ctrl.var(axis=0, ddof=1) if n_c > 1 else np.zeros_like(mean_c)
    var_p = X_pert.var(axis=0, ddof=1) if n_p > 1 else np.zeros_like(mean_p)
    se_sq = var_c / max(n_c, 1) + var_p / max(n_p, 1)
    se = np.sqrt(se_sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.where(se > 0, lfcs / se, 0.0)
        df_num = se_sq ** 2
        df_den = (var_c / max(n_c, 1)) ** 2 / max(n_c - 1, 1) + \
                 (var_p / max(n_p, 1)) ** 2 / max(n_p - 1, 1)
        df = np.where(df_den > 0, df_num / df_den, 1.0)
    pvals = 2.0 * stats.t.sf(np.abs(t_stats), df)
    pvals = np.nan_to_num(np.where(se > 0, pvals, 1.0), nan=1.0)
    return pvals, lfcs


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    if np.all(y_score == y_score[0]):
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def main():
    args = parse_args()
    phase0 = Path(args.phase0_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Load Phase 0 artefacts ----
    attention = np.load(phase0 / "attention.npy")          # (L, H, n_hvg, n_hvg)
    corr = np.load(phase0 / "corr_spearman.npy")            # (n_hvg, n_hvg)
    ctrl_expr = np.load(phase0 / "ctrl_expression.npy")     # (n_ctrl, n_hvg) log1p
    hvg = pd.read_csv(phase0 / "hvg_genes.tsv", sep="\t")
    gene_feat = pd.read_parquet(phase0 / "gene_features.parquet")
    n_layers, n_heads, n_hvg, _ = attention.shape
    print(f"[phase1] attention: {attention.shape}, corr: {corr.shape}, "
          f"ctrl_expr: {ctrl_expr.shape}, hvg: {len(hvg)}")

    # Layer-mean and layer-max over heads (collapses H dim)
    attn_layer_mean = attention.mean(axis=1)                # (L, n_hvg, n_hvg)
    attn_layer_max = attention.max(axis=1)                  # (L, n_hvg, n_hvg)

    hvg_symbols = hvg["gene"].str.upper().to_numpy()
    hvg_set = {g: i for i, g in enumerate(hvg_symbols)}
    aido_slot_to_hvg = dict(zip(hvg["aido_slot"].astype(int).to_numpy(),
                                 np.arange(n_hvg)))

    # ---- Load perturbation dataset ----
    dataset_path = _Path(args.dataset_path)
    print(f"[phase1] loading h5ad {dataset_path}")
    a = sc.read_h5ad(dataset_path, backed="r")
    obs = a.obs.copy()

    # Filter to cell line
    if "cell_line" in obs.columns:
        line_mask = obs["cell_line"].astype(str).str.lower() == args.cell_line.lower()
    else:
        line_mask = np.ones(len(obs), dtype=bool)
    obs_line = obs.loc[line_mask.values].copy()
    obs_line["row_idx"] = np.where(line_mask.values)[0]
    print(f"[phase1] {len(obs_line)} cells in cell_line={args.cell_line}")

    # Find perturbations that (a) have ≥ min_pert_cells cells and (b) target a gene in HVG set
    pert_counts = obs_line.groupby("gene").size()
    pert_counts = pert_counts[pert_counts >= args.min_pert_cells]
    if "non-targeting" in pert_counts.index:
        pert_counts = pert_counts.drop("non-targeting")
    print(f"[phase1] {len(pert_counts)} perturbations with ≥{args.min_pert_cells} cells")

    # Subset to perturbations whose target gene symbol is in the HVG set
    pert_to_hvg = {}
    for g in pert_counts.index:
        gu = str(g).upper()
        if gu in hvg_set:
            pert_to_hvg[g] = hvg_set[gu]
    print(f"[phase1] {len(pert_to_hvg)} perturbations have target in HVG set")

    if args.max_perturbations is not None:
        keep = list(pert_to_hvg.keys())[:args.max_perturbations]
        pert_to_hvg = {k: pert_to_hvg[k] for k in keep}
        print(f"[phase1] capped to {len(pert_to_hvg)} perturbations (smoke mode)")

    # Precompute source gene positions in the source h5ad's var order (for DE calling on HVG genes)
    var_names_upper = np.char.upper(a.var_names.to_numpy().astype(str))
    src_pos = np.array([np.where(var_names_upper == g)[0][0] if np.any(var_names_upper == g) else -1
                        for g in hvg_symbols], dtype=np.int64)
    present_mask = src_pos >= 0
    src_pos_present = src_pos[present_mask]
    hvg_pos_present = np.where(present_mask)[0]
    print(f"[phase1] {present_mask.sum()}/{n_hvg} HVGs have a direct match in source h5ad var_names")

    # Pull control cells (non-targeting, same cell line) once; we'll use the SAME
    # n_ctrl cells as used in Phase 0 if possible — but the DE calling uses the
    # full non-targeting pool for statistical power.
    ctrl_obs = obs_line[obs_line["gene"].astype(str) == "non-targeting"]
    ctrl_row_idx = ctrl_obs["row_idx"].to_numpy()
    print(f"[phase1] {len(ctrl_row_idx)} non-targeting cells for DE calling")

    # Cap ctrl size for memory safety
    if len(ctrl_row_idx) > 5000:
        rng = np.random.default_rng(0)
        ctrl_row_idx = rng.choice(ctrl_row_idx, size=5000, replace=False)
        ctrl_row_idx.sort()

    t0 = time.time()
    ctrl_slice = a[ctrl_row_idx].to_memory()
    Xc_raw = ctrl_slice.X
    if hasattr(Xc_raw, "toarray"):
        Xc_raw = Xc_raw.toarray()
    Xc_raw = Xc_raw.astype(np.float32)
    # log1p(CP10K)
    total_c = Xc_raw.sum(axis=1, keepdims=True).clip(min=1)
    Xc = np.log1p(Xc_raw / total_c * 1e4)
    Xc_hvg = np.zeros((Xc.shape[0], n_hvg), dtype=np.float32)
    Xc_hvg[:, hvg_pos_present] = Xc[:, src_pos_present]
    del Xc, Xc_raw
    print(f"[phase1] ctrl matrix for DE: {Xc_hvg.shape}, loaded in {time.time()-t0:.1f}s")

    # ---- Per-perturbation DE calling + AUROC scoring ----
    records = []
    attn_profile_layers = []   # (pert, layer, auroc_mean_head, auroc_max_head)
    skipped_by_de = 0
    skipped_by_cells = 0

    for i, (pert_name, g_hvg) in enumerate(pert_to_hvg.items()):
        pert_rows = obs_line[obs_line["gene"].astype(str) == pert_name]["row_idx"].to_numpy()
        if len(pert_rows) < args.min_pert_cells:
            skipped_by_cells += 1
            continue
        if len(pert_rows) > 500:
            rng = np.random.default_rng(i)
            pert_rows = rng.choice(pert_rows, size=500, replace=False)
            pert_rows.sort()

        pert_slice = a[pert_rows].to_memory()
        Xp_raw = pert_slice.X
        if hasattr(Xp_raw, "toarray"):
            Xp_raw = Xp_raw.toarray()
        Xp_raw = Xp_raw.astype(np.float32)
        total_p = Xp_raw.sum(axis=1, keepdims=True).clip(min=1)
        Xp = np.log1p(Xp_raw / total_p * 1e4)
        Xp_hvg = np.zeros((Xp.shape[0], n_hvg), dtype=np.float32)
        Xp_hvg[:, hvg_pos_present] = Xp[:, src_pos_present]
        del Xp, Xp_raw

        pvals, lfcs = welch_t_test(Xc_hvg, Xp_hvg)
        _, padj, _, _ = multipletests(pvals, alpha=args.de_alpha, method="fdr_bh")
        de_mask = (padj < args.de_alpha) & (np.abs(lfcs) > args.lfc_threshold)
        # Exclude the perturbed gene itself from evaluation (trivial positive)
        de_mask[g_hvg] = False
        # Build candidate targets: every HVG except the source gene itself
        candidate = np.ones(n_hvg, dtype=bool)
        candidate[g_hvg] = False
        y_true = de_mask[candidate].astype(int)
        n_de = int(y_true.sum())
        if n_de < args.min_de_targets:
            skipped_by_de += 1
            continue

        # Score baselines
        row_attn_layer_mean = attn_layer_mean[:, g_hvg, :][:, candidate]       # (L, n_hvg-1)
        row_attn_layer_max = attn_layer_max[:, g_hvg, :][:, candidate]         # (L, n_hvg-1)
        row_corr = corr[g_hvg, candidate]                                       # (n_hvg-1,)

        var_score = gene_feat["variance"].to_numpy()[candidate]
        mean_score = gene_feat["mean_expression"].to_numpy()[candidate]
        oneminusdrop = gene_feat["one_minus_dropout"].to_numpy()[candidate]
        tfod_score = gene_feat["tf_out_degree"].to_numpy()[candidate]

        # Correlation & gene-level
        records.append({"pert": pert_name, "scorer": "correlation", "layer": -1, "auroc": safe_auroc(y_true, row_corr), "n_de": n_de, "n_cand": len(y_true)})
        records.append({"pert": pert_name, "scorer": "variance", "layer": -1, "auroc": safe_auroc(y_true, var_score), "n_de": n_de, "n_cand": len(y_true)})
        records.append({"pert": pert_name, "scorer": "mean_expression", "layer": -1, "auroc": safe_auroc(y_true, mean_score), "n_de": n_de, "n_cand": len(y_true)})
        records.append({"pert": pert_name, "scorer": "one_minus_dropout", "layer": -1, "auroc": safe_auroc(y_true, oneminusdrop), "n_de": n_de, "n_cand": len(y_true)})
        records.append({"pert": pert_name, "scorer": "tf_out_degree", "layer": -1, "auroc": safe_auroc(y_true, tfod_score), "n_de": n_de, "n_cand": len(y_true)})

        # Per-layer attention scores (mean over heads; max over heads)
        for L in range(n_layers):
            records.append({"pert": pert_name, "scorer": "attention_layer_mean", "layer": L, "auroc": safe_auroc(y_true, row_attn_layer_mean[L]), "n_de": n_de, "n_cand": len(y_true)})
            records.append({"pert": pert_name, "scorer": "attention_layer_max", "layer": L, "auroc": safe_auroc(y_true, row_attn_layer_max[L]), "n_de": n_de, "n_cand": len(y_true)})

        if (i + 1) % 10 == 0 or i == 0:
            print(f"[phase1]   processed {i+1}/{len(pert_to_hvg)} perturbations, latest={pert_name} n_de={n_de}")

    a.file.close()
    print(f"[phase1] skipped {skipped_by_de} perts for <{args.min_de_targets} DE; "
          f"{skipped_by_cells} for <{args.min_pert_cells} cells")

    df = pd.DataFrame.from_records(records)
    df.to_parquet(out / "per_perturbation_auroc.parquet")
    print(f"[phase1] wrote per_perturbation_auroc.parquet ({len(df)} rows, "
          f"{df['pert'].nunique()} perturbations)")

    # ---- Summary statistics ----
    def per_pert_mean(scorer: str, layer: int = -1) -> np.ndarray:
        sub = df[(df["scorer"] == scorer) & (df["layer"] == layer)]
        return sub["auroc"].to_numpy()

    # Pick best attention layer by mean AUROC across perts (nested-CV would be better;
    # this is the "CV-selected primary layer" proxy)
    layer_profile = (
        df[df["scorer"] == "attention_layer_mean"]
        .groupby("layer")["auroc"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .sort_values("layer")
    )
    layer_profile.to_csv(out / "attention_layer_profile.tsv", sep="\t", index=False)
    print(f"[phase1] attention-layer profile:")
    print(layer_profile.to_string(index=False))
    best_layer = int(layer_profile.loc[layer_profile["mean"].idxmax(), "layer"])
    print(f"[phase1] CV-free primary layer (max mean AUROC): L{best_layer}")

    # Per-perturbation AUROCs at the primary layer
    attn_primary = df[(df["scorer"] == "attention_layer_mean") & (df["layer"] == best_layer)].set_index("pert")["auroc"]
    corr_per = df[df["scorer"] == "correlation"].set_index("pert")["auroc"]
    var_per = df[df["scorer"] == "variance"].set_index("pert")["auroc"]
    mean_per = df[df["scorer"] == "mean_expression"].set_index("pert")["auroc"]
    drop_per = df[df["scorer"] == "one_minus_dropout"].set_index("pert")["auroc"]
    tfod_per = df[df["scorer"] == "tf_out_degree"].set_index("pert")["auroc"]

    common = attn_primary.index.intersection(corr_per.index).intersection(var_per.index)
    attn_v = attn_primary.loc[common].to_numpy()
    corr_v = corr_per.loc[common].to_numpy()
    var_v = var_per.loc[common].to_numpy()
    mean_v = mean_per.loc[common].to_numpy()
    drop_v = drop_per.loc[common].to_numpy()
    tfod_v = tfod_per.loc[common].to_numpy()

    def wilcoxon_pair(a, b, label):
        a = np.asarray(a); b = np.asarray(b)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 5:
            return {"label": label, "n": int(ok.sum()), "delta": None, "p": None}
        res = stats.wilcoxon(a[ok], b[ok], zero_method="zsplit", alternative="two-sided")
        return {"label": label, "n": int(ok.sum()),
                "mean_a": float(np.mean(a[ok])), "mean_b": float(np.mean(b[ok])),
                "delta": float(np.mean(a[ok]) - np.mean(b[ok])),
                "stat": float(res.statistic), "p": float(res.pvalue)}

    summary = {
        "n_perturbations": int(len(common)),
        "primary_attention_layer": best_layer,
        "mean_auroc": {
            "attention_layer_mean": float(np.nanmean(attn_v)),
            "correlation": float(np.nanmean(corr_v)),
            "variance": float(np.nanmean(var_v)),
            "mean_expression": float(np.nanmean(mean_v)),
            "one_minus_dropout": float(np.nanmean(drop_v)),
            "tf_out_degree": float(np.nanmean(tfod_v)),
        },
        "paired_wilcoxon": [
            wilcoxon_pair(var_v, corr_v, "variance - correlation"),
            wilcoxon_pair(mean_v, corr_v, "mean_expression - correlation"),
            wilcoxon_pair(drop_v, corr_v, "(1-dropout) - correlation"),
            wilcoxon_pair(tfod_v, corr_v, "tf_out_degree - correlation"),
            wilcoxon_pair(var_v, attn_v, "variance - attention_primary_layer"),
            wilcoxon_pair(mean_v, attn_v, "mean_expression - attention_primary_layer"),
            wilcoxon_pair(drop_v, attn_v, "(1-dropout) - attention_primary_layer"),
            wilcoxon_pair(attn_v, corr_v, "attention_primary_layer - correlation"),
        ],
    }
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[phase1] summary.json:")
    print(json.dumps(summary, indent=2))
    print(f"[phase1] DONE -> {out}")


if __name__ == "__main__":
    main()
