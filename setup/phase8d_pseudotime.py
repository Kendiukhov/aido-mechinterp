"""Phase 8d: pseudotime directionality audit.

The paper's framing: diffusion pseudotime (Haghverdi et al. 2016) is
often used as a post-hoc validator for regulatory direction, but only
21.4% of curated TRRUST TF→target pairs are directionally consistent
with pseudotime on the paper's dataset.

This test does NOT require AIDO.Cell attention — it's a pre-check of
whether pseudotime is a useful validator at all on the data. Reports
the fraction of TRRUST pairs whose TF and target expression are
directionally consistent with pseudotime, stratified by TRRUST mode
(Activation / Repression / Unknown).

Inputs: Tabula Sapiens immune h5ad (has pre-computed X_pca, X_scvi,
        neighbors, X_umap in obsm).
Outputs: phase8d/report.json + per_pair_consistency.tsv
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import TRRUST_TSV

TS_IMMUNE = Path("/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-work/single_cell_mechinterp/data/raw/tabula_sapiens_immune_subset_20000.h5ad")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=str(TS_IMMUNE))
    p.add_argument("--n_cells_subsample", type=int, default=10000)
    p.add_argument("--min_corr_magnitude", type=float, default=0.05)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[phase8d] loading {args.dataset}")
    a = sc.read_h5ad(args.dataset)
    print(f"[phase8d] shape: {a.shape}, obsm: {list(a.obsm.keys())[:6]}")

    if args.n_cells_subsample and a.n_obs > args.n_cells_subsample:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(a.n_obs, size=args.n_cells_subsample, replace=False)
        a = a[keep].copy()
        print(f"[phase8d] subsampled to {a.n_obs} cells")

    # --- Diffusion pseudotime ---
    # Use existing scvi embedding + neighbors if present; otherwise compute.
    if "X_scvi" not in a.obsm:
        sc.pp.pca(a, n_comps=30)
        sc.pp.neighbors(a, n_neighbors=15)
    else:
        sc.pp.neighbors(a, n_neighbors=15, use_rep="X_scvi")
    sc.tl.diffmap(a, n_comps=10)
    # Pick the cell with the lowest first-diffusion-component as root — a
    # classic "start of trajectory" heuristic when no explicit root is given.
    a.uns["iroot"] = int(np.argmin(a.obsm["X_diffmap"][:, 1]))
    sc.tl.dpt(a, n_dcs=10)
    pseudotime = a.obs["dpt_pseudotime"].to_numpy()
    ok_pt = np.isfinite(pseudotime)
    pseudotime = pseudotime[ok_pt]
    a = a[ok_pt].copy()
    print(f"[phase8d] dpt computed: range {pseudotime.min():.3f} – {pseudotime.max():.3f}")

    # --- Per-gene correlation with pseudotime ---
    # Use log1p-normalised expression for correlation stability.
    Xraw = a.X
    if hasattr(Xraw, "toarray"): Xraw = Xraw.toarray()
    Xraw = Xraw.astype(np.float32)
    total = Xraw.sum(axis=1, keepdims=True).clip(min=1)
    Xn = np.log1p(Xraw / total * 1e4)

    # TS uses Ensembl IDs in var_names but holds gene symbols in var.feature_name
    if "feature_name" in a.var.columns:
        gene_names = np.char.upper(a.var["feature_name"].to_numpy().astype(str))
    else:
        gene_names = np.char.upper(a.var_names.to_numpy().astype(str))
    # Compute Spearman correlation of each gene with pseudotime
    # ranked_pt: convert pseudotime to ranks once
    rk_pt = stats.rankdata(pseudotime)
    rk_pt_c = rk_pt - rk_pt.mean()
    rk_pt_sd = np.sqrt((rk_pt_c**2).sum())

    print(f"[phase8d] ranking {Xn.shape[1]} genes vs pseudotime")
    # Rank columns of Xn and compute Pearson of ranks = Spearman
    rho = np.zeros(Xn.shape[1], dtype=np.float32)
    # Vectorised per-gene Spearman
    ranks_gene = np.apply_along_axis(stats.rankdata, 0, Xn)  # expensive
    gr_c = ranks_gene - ranks_gene.mean(axis=0, keepdims=True)
    denom = np.sqrt((gr_c**2).sum(axis=0)) * rk_pt_sd + 1e-12
    rho = (gr_c.T @ rk_pt_c) / denom

    # --- TRRUST directional consistency ---
    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    gene_idx = {g: i for i, g in enumerate(gene_names)}

    records = []
    for _, r in trrust.iterrows():
        tf, tgt, mode = r["tf"], r["target"], r["mode"]
        if tf not in gene_idx or tgt not in gene_idx:
            continue
        r_tf, r_tgt = float(rho[gene_idx[tf]]), float(rho[gene_idx[tgt]])
        consistent = None
        if abs(r_tf) < args.min_corr_magnitude or abs(r_tgt) < args.min_corr_magnitude:
            consistent = None   # too flat to call direction
        elif mode == "Activation":
            consistent = (np.sign(r_tf) == np.sign(r_tgt))
        elif mode == "Repression":
            consistent = (np.sign(r_tf) != np.sign(r_tgt))
        else:
            consistent = None   # unknown mode: can't call direction
        records.append({"tf": tf, "target": tgt, "mode": mode,
                        "rho_tf_pseudotime": r_tf,
                        "rho_target_pseudotime": r_tgt,
                        "consistent": (bool(consistent) if consistent is not None else None)})
    df = pd.DataFrame(records)
    # Re-cast consistent column: object → nullable BooleanDtype so .sum/.mean behave numerically
    df["consistent"] = df["consistent"].astype("boolean")
    df.to_csv(out / "per_pair_consistency.tsv", sep="\t", index=False)

    callable_df = df[df["consistent"].notna()]
    dir_known = df[df["mode"].isin(["Activation", "Repression"])]
    dir_known_callable = dir_known[dir_known["consistent"].notna()]

    summary = {
        "dataset": str(args.dataset),
        "n_cells_used": int(a.n_obs),
        "n_trrust_pairs_total": int(len(trrust)),
        "n_trrust_pairs_with_both_genes_in_data": int(len(df)),
        "n_pairs_direction_known": int(len(dir_known)),
        "n_pairs_callable_direction_known": int(len(dir_known_callable)),
        "fraction_consistent_overall": float(callable_df["consistent"].mean()) if len(callable_df) else None,
        "fraction_consistent_direction_known": float(dir_known_callable["consistent"].mean()) if len(dir_known_callable) else None,
        "fraction_consistent_activation": float(
            dir_known_callable[dir_known_callable["mode"] == "Activation"]["consistent"].mean()
        ) if (dir_known_callable["mode"] == "Activation").any() else None,
        "fraction_consistent_repression": float(
            dir_known_callable[dir_known_callable["mode"] == "Repression"]["consistent"].mean()
        ) if (dir_known_callable["mode"] == "Repression").any() else None,
        "binomial_test_vs_0.5_direction_known": None,
    }
    if len(dir_known_callable) >= 5:
        n_consistent = int(dir_known_callable["consistent"].sum())
        n_total = int(len(dir_known_callable))
        binom = stats.binomtest(n_consistent, n_total, 0.5, alternative="two-sided")
        summary["binomial_test_vs_0.5_direction_known"] = {
            "n_consistent": n_consistent,
            "n_total": n_total,
            "proportion": n_consistent / n_total,
            "p": float(binom.pvalue),
        }

    with open(out / "report.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[phase8d] DONE -> {out}")


if __name__ == "__main__":
    main()
