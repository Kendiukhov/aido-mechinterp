"""Phase 4: head-mask ablation — REDUCED to the post-hoc variant.

The paper's Phase 4 runs forward passes with `head_mask` set during
the forward. Its measured quantity — perturbation-first AUROC under
ablation — is the AUROC of attention edges where the edge score is the
mean over heads of per-head attention. Masking heads is therefore
equivalent to re-computing the head-mean over the non-ablated subset.
This is what we do here: a cheap post-hoc analysis that tests the
paper's criterion (d.i) "top-k TRRUST-ranked ablation produces monotone
AUROC degradation; random-k matches or exceeds at matched k". We
cannot evaluate the paper's orthogonal interventions (MLP ablation,
uniform attention) or the hidden-state-cosine intervention-fidelity
diagnostics without new forward passes.

Inputs:  phase0/attention.npy, phase1/per_perturbation_auroc.parquet,
         phase1/summary.json (primary layer), TRRUST reference
Outputs: phase4/head_rankings.tsv (per-head TRRUST AUROC and pert AUROC)
         phase4/ablation_report.json (per-condition AUROC + Wilcoxon vs baseline)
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
from extract_phase0 import K562_H5AD, TRRUST_TSV
from phase1_trivial_baselines import welch_t_test, safe_auroc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--phase0_dir", default="phase0")
    p.add_argument("--out", required=True)
    p.add_argument("--cell_line", default="k562")
    p.add_argument("--dataset_path", default=str(K562_H5AD))
    p.add_argument("--k_ablate", type=int, default=5)
    p.add_argument("--n_random_replicates", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_trrust_label_matrix(trrust_pairs: set, hvg_symbols: np.ndarray) -> np.ndarray:
    hvg_set = {g: i for i, g in enumerate(np.char.upper(hvg_symbols.astype(str)))}
    n = len(hvg_symbols)
    mat = np.zeros((n, n), dtype=np.uint8)
    for tf, tgt in trrust_pairs:
        if tf in hvg_set and tgt in hvg_set:
            mat[hvg_set[tf], hvg_set[tgt]] = 1
    return mat


def per_head_trrust_auroc(attention: np.ndarray, trrust_mat: np.ndarray) -> np.ndarray:
    """Return (n_layers, n_heads) AUROC of each head vs TRRUST labels."""
    L, H, n, _ = attention.shape
    y = trrust_mat.flatten()
    out = np.zeros((L, H), dtype=np.float32)
    if y.sum() == 0 or y.sum() == y.size:
        return out
    for l in range(L):
        for h in range(H):
            s = attention[l, h].flatten()
            out[l, h] = roc_auc_score(y, s)
    return out


def per_pert_auroc_with_head_subset(attention_subset_mean: np.ndarray,
                                      per_pert_de_labels: dict,
                                      hvg_pos_to_de: dict) -> np.ndarray:
    """For each perturbation, compute AUROC of attention edges (source=pert,
    target=HVGs except source) against DE labels. Returns (n_perts,) array
    of AUROCs.

    attention_subset_mean: (n_hvg, n_hvg) — the source-to-target edge matrix
                           obtained by averaging over a selected head subset
                           at the primary layer.
    per_pert_de_labels: dict[pert_name -> (y_true, source_hvg_idx, candidate_mask)]
    """
    aurocs = {}
    for p, (y_true, src, cand) in per_pert_de_labels.items():
        scores = attention_subset_mean[src][cand]
        aurocs[p] = safe_auroc(y_true, scores)
    return aurocs


def entropy(v: np.ndarray, eps: float = 1e-12) -> float:
    v = np.maximum(v, eps)
    v = v / v.sum()
    return float(-(v * np.log(v)).sum())


def head_entropy_map(attention: np.ndarray) -> np.ndarray:
    """Mean row-entropy of each (layer, head) attention matrix."""
    L, H, n, _ = attention.shape
    out = np.zeros((L, H), dtype=np.float32)
    for l in range(L):
        for h in range(H):
            # attention[l, h, i, :] — each row is a distribution (ish; was
            # restricted to HVG cols so rows sum to ≤ 1; normalise)
            rows = attention[l, h]
            row_sums = rows.sum(axis=1, keepdims=True).clip(min=1e-12)
            rows = rows / row_sums
            ent = -(rows * np.log(rows + 1e-12)).sum(axis=1)
            out[l, h] = float(ent.mean())
    return out


def load_de_labels_for_perts(args, hvg_df: pd.DataFrame) -> dict:
    """Re-derive per-perturbation DE labels (same logic as Phase 1)."""
    from phase1_trivial_baselines import welch_t_test

    hvg_sym = hvg_df["gene"].str.upper().to_numpy()
    hvg_set = {g: i for i, g in enumerate(hvg_sym)}

    print(f"[phase4] loading perturbation data from {args.dataset_path}")
    a = sc.read_h5ad(args.dataset_path, backed="r")
    obs = a.obs.copy()
    if "cell_line" in obs.columns:
        line_mask = obs["cell_line"].astype(str).str.lower() == args.cell_line.lower()
    else:
        line_mask = np.ones(len(obs), dtype=bool)
    obs_line = obs.loc[line_mask.values].copy()
    obs_line["row_idx"] = np.where(line_mask.values)[0]
    pert_counts = obs_line.groupby("gene").size()
    pert_counts = pert_counts[pert_counts >= 20]
    if "non-targeting" in pert_counts.index:
        pert_counts = pert_counts.drop("non-targeting")
    pert_to_hvg = {g: hvg_set[str(g).upper()] for g in pert_counts.index
                   if str(g).upper() in hvg_set}

    # Controls
    ctrl_obs = obs_line[obs_line["gene"].astype(str) == "non-targeting"]
    ctrl_rows = ctrl_obs["row_idx"].to_numpy()
    if len(ctrl_rows) > 5000:
        rng = np.random.default_rng(0)
        ctrl_rows = np.sort(rng.choice(ctrl_rows, size=5000, replace=False))

    var_up = np.char.upper(a.var_names.to_numpy().astype(str))
    src_pos = np.array([np.where(var_up == g)[0][0] if np.any(var_up == g) else -1
                        for g in hvg_sym], dtype=np.int64)
    present = src_pos >= 0
    src_pos_present = src_pos[present]
    hvg_pos_present = np.where(present)[0]

    Xc = a[ctrl_rows].to_memory().X
    if hasattr(Xc, "toarray"): Xc = Xc.toarray()
    Xc = Xc.astype(np.float32)
    total = Xc.sum(axis=1, keepdims=True).clip(min=1)
    Xc = np.log1p(Xc / total * 1e4)
    Xc_hvg = np.zeros((Xc.shape[0], len(hvg_sym)), dtype=np.float32)
    Xc_hvg[:, hvg_pos_present] = Xc[:, src_pos_present]

    de_labels = {}
    for p, src in pert_to_hvg.items():
        pert_rows = obs_line[obs_line["gene"].astype(str) == p]["row_idx"].to_numpy()
        if len(pert_rows) < 20:
            continue
        if len(pert_rows) > 500:
            rng = np.random.default_rng(hash(p) & 0xffffffff)
            pert_rows = np.sort(rng.choice(pert_rows, size=500, replace=False))
        Xp = a[pert_rows].to_memory().X
        if hasattr(Xp, "toarray"): Xp = Xp.toarray()
        Xp = Xp.astype(np.float32)
        total = Xp.sum(axis=1, keepdims=True).clip(min=1)
        Xp = np.log1p(Xp / total * 1e4)
        Xp_hvg = np.zeros((Xp.shape[0], len(hvg_sym)), dtype=np.float32)
        Xp_hvg[:, hvg_pos_present] = Xp[:, src_pos_present]

        pvals, lfcs = welch_t_test(Xc_hvg, Xp_hvg)
        _, padj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
        de_mask = (padj < 0.05) & (np.abs(lfcs) > 0.5)
        de_mask[src] = False
        if de_mask.sum() < 5:
            continue
        cand = np.ones(len(hvg_sym), dtype=bool)
        cand[src] = False
        de_labels[p] = (de_mask[cand].astype(int), src, cand)

    a.file.close()
    return de_labels


def main():
    args = parse_args()
    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    attention = np.load(base / args.phase0_dir / "attention.npy")  # (L, H, n, n)
    hvg = pd.read_csv(base / args.phase0_dir / "hvg_genes.tsv", sep="\t")
    n_layers, n_heads = attention.shape[:2]
    print(f"[phase4] attention {attention.shape}")

    # --- TRRUST labels ---
    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    trrust_pairs = set(zip(trrust["tf"], trrust["target"]))
    trrust_mat = build_trrust_label_matrix(trrust_pairs, hvg["gene"].to_numpy())
    print(f"[phase4] TRRUST pairs in HVG grid: {int(trrust_mat.sum())}")

    # --- Rank heads ---
    print("[phase4] computing per-head TRRUST AUROC ...")
    t0 = time.time()
    trrust_auc = per_head_trrust_auroc(attention, trrust_mat)   # (L, H)
    print(f"[phase4] per-head TRRUST AUROC done in {time.time()-t0:.0f}s")

    print("[phase4] computing per-head entropy ...")
    t0 = time.time()
    ent_map = head_entropy_map(attention)                        # (L, H)
    print(f"[phase4] per-head entropy done in {time.time()-t0:.0f}s")

    head_df = []
    for l in range(n_layers):
        for h in range(n_heads):
            head_df.append({
                "layer": l, "head": h,
                "trrust_auroc": float(trrust_auc[l, h]),
                "entropy": float(ent_map[l, h]),
            })
    head_df = pd.DataFrame(head_df)
    head_df.to_csv(out / "head_rankings.tsv", sep="\t", index=False)

    # --- Pick primary layer from Phase 1 ---
    with open(base / "phase1" / "summary.json") as fh:
        primary_L = int(json.load(fh)["primary_attention_layer"])
    print(f"[phase4] primary layer L{primary_L}")

    # --- Rank heads AT the primary layer by TRRUST AUROC ---
    heads_at_L = head_df[head_df["layer"] == primary_L].sort_values("trrust_auroc", ascending=False)
    top_heads = heads_at_L.head(args.k_ablate)["head"].to_numpy()
    bottom_heads = heads_at_L.tail(args.k_ablate)["head"].to_numpy()
    # Entropy-matched: pick heads with entropy closest to the top-k mean entropy
    top_ent_mean = heads_at_L.head(args.k_ablate)["entropy"].mean()
    other_heads = heads_at_L.iloc[args.k_ablate:]
    ent_matched = (other_heads
                   .assign(dist=lambda d: np.abs(d["entropy"] - top_ent_mean))
                   .sort_values("dist")
                   .head(args.k_ablate)["head"].to_numpy())

    print(f"[phase4] top-{args.k_ablate} TRRUST-ranked heads at L{primary_L}: "
          f"{top_heads.tolist()}")
    print(f"[phase4] bottom-{args.k_ablate}: {bottom_heads.tolist()}")
    print(f"[phase4] entropy-matched-{args.k_ablate}: {ent_matched.tolist()}")

    # --- Build DE labels ---
    de_labels = load_de_labels_for_perts(args, hvg)
    print(f"[phase4] built DE labels for {len(de_labels)} perturbations")

    # --- Compute per-perturbation AUROC under each mask condition ---
    def mean_over_heads(layer_attn: np.ndarray, keep_heads: np.ndarray) -> np.ndarray:
        # layer_attn: (H, n, n); keep_heads: indices of heads to INCLUDE
        return layer_attn[keep_heads].mean(axis=0)

    all_heads = np.arange(n_heads)
    L_attn = attention[primary_L]   # (H, n, n)

    rng = np.random.default_rng(args.seed)
    conditions = {}
    conditions["baseline_all_heads"]    = all_heads
    conditions[f"ablate_top_{args.k_ablate}_trrust"] = np.setdiff1d(all_heads, top_heads)
    conditions[f"ablate_bottom_{args.k_ablate}"] = np.setdiff1d(all_heads, bottom_heads)
    conditions[f"ablate_entropy_matched_{args.k_ablate}"] = np.setdiff1d(all_heads, ent_matched)
    for i in range(args.n_random_replicates):
        rnd = rng.choice(all_heads, size=args.k_ablate, replace=False)
        conditions[f"ablate_random_{args.k_ablate}_seed{i}"] = np.setdiff1d(all_heads, rnd)

    per_cond_results = {}
    for name, keep in conditions.items():
        edge_mat = mean_over_heads(L_attn, keep)
        pert_aurocs = {p: safe_auroc(y, edge_mat[src][cand])
                       for p, (y, src, cand) in de_labels.items()}
        per_cond_results[name] = pert_aurocs

    # --- Paired Wilcoxon of each condition vs baseline ---
    baseline = per_cond_results["baseline_all_heads"]
    perts_common = sorted(baseline.keys())
    b_vec = np.array([baseline[p] for p in perts_common])

    def wilcoxon_vs_baseline(c_vec: np.ndarray) -> dict:
        ok = np.isfinite(c_vec) & np.isfinite(b_vec)
        if ok.sum() < 5:
            return {"n": int(ok.sum()), "delta": None, "p": None}
        res = stats.wilcoxon(c_vec[ok], b_vec[ok], zero_method="zsplit",
                              alternative="two-sided")
        return {"n": int(ok.sum()),
                "mean_cond": float(np.nanmean(c_vec)),
                "mean_baseline": float(np.nanmean(b_vec)),
                "delta": float(np.nanmean(c_vec) - np.nanmean(b_vec)),
                "stat": float(res.statistic), "p": float(res.pvalue)}

    summary = {
        "primary_layer": primary_L,
        "n_perts": len(perts_common),
        "k_ablate": args.k_ablate,
        "top_heads_at_primary": top_heads.tolist(),
        "bottom_heads_at_primary": bottom_heads.tolist(),
        "entropy_matched_at_primary": ent_matched.tolist(),
        "baseline_mean_auroc": float(np.nanmean(b_vec)),
    }
    comparisons = {}
    for name in conditions:
        if name == "baseline_all_heads":
            continue
        c_vec = np.array([per_cond_results[name][p] for p in perts_common])
        comparisons[name] = wilcoxon_vs_baseline(c_vec)
    summary["comparisons_vs_baseline"] = comparisons

    # Criterion (d.i) partial check
    top_delta = comparisons[f"ablate_top_{args.k_ablate}_trrust"]["delta"]
    rand_deltas = [comparisons[f"ablate_random_{args.k_ablate}_seed{i}"]["delta"]
                   for i in range(args.n_random_replicates)]
    summary["criterion_d_i_top_vs_random"] = {
        "top_delta": top_delta,
        "random_deltas": rand_deltas,
        "top_is_larger_in_magnitude": (abs(top_delta) > max(abs(d) for d in rand_deltas))
                                       if (top_delta is not None and all(d is not None for d in rand_deltas))
                                       else None,
    }

    with open(out / "ablation_report.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[phase4] DONE -> {out}")


if __name__ == "__main__":
    main()
