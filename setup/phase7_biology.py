"""Phase 7: multi-database biological characterisation of attention layers.

Computes per-layer AUROC of attention edges against each of the reference
networks available in
`/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-work/...`:
    - TRRUST v2 (curated TF→target)
    - DoRothEA (curated TF→target, confidence-stratified)
    - OmniPath interactions (general protein)
    - OmniPath intercell (cell-cell signalling)
    - BEeline GSD (yeast-curated; cross-domain sanity check)

Also computes partial Spearman of attention-vs-TRRUST controlling for
Spearman-expression similarity — tests the "attention ≠ co-expression"
claim at the layer level.

We SKIP the paper's STRING (≥700, ≥900), Reactome, KEGG, GO BP references
because those files aren't present locally. The 5 references we DO have
include both regulatory (TRRUST, DoRothEA) and PPI/signalling (OmniPath)
categories, so we can still assemble a per-layer hierarchy (PPI vs
regulation).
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

NETWORK_DIR = Path("/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-work/single_cell_mechinterp/external/networks")
NETWORK_DIR2 = Path("/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-work/network_inference/data")


def load_trrust() -> set:
    df = pd.read_csv(NETWORK_DIR / "trrust_human.tsv", sep="\t", header=None,
                     names=["tf", "target", "mode", "pmid"])
    return set(zip(df["tf"].str.upper(), df["target"].str.upper()))


def load_dorothea(confidence_levels=("A", "B", "C")) -> set:
    df = pd.read_csv(NETWORK_DIR / "dorothea_human.tsv", sep="\t")
    df = df[df["confidence"].isin(confidence_levels)]
    return set(zip(df["source"].str.upper(), df["target"].str.upper()))


def load_omnipath_interactions() -> set:
    df = pd.read_csv(NETWORK_DIR2 / "omnipath_interactions.tsv", sep="\t")
    # symmetric PPI-like: both directions
    edges = set()
    for _, r in df.iterrows():
        a = str(r.get("source_genesymbol", "")).upper()
        b = str(r.get("target_genesymbol", "")).upper()
        if a and b and a != b:
            edges.add((a, b))
            edges.add((b, a))
    return edges


def load_omnipath_intercell() -> set:
    """Build a symmetric co-category graph from OmniPath intercell:
    gene pairs that share the same `category` are considered 'connected'."""
    df = pd.read_csv(NETWORK_DIR / "omnipath_intercell.tsv", sep="\t")
    if "genesymbol" not in df.columns or "category" not in df.columns:
        return set()
    # Filter to plausible categories (receptor, ligand, secreted, etc.)
    keep = df[df["category"].isin(["receptor", "ligand", "secreted",
                                    "transmembrane", "cell_surface"])]
    edges = set()
    for cat, grp in keep.groupby("category"):
        genes = grp["genesymbol"].astype(str).str.upper().unique()
        # pairs within a category
        for i, g1 in enumerate(genes):
            for g2 in genes[i+1:]:
                edges.add((g1, g2))
                edges.add((g2, g1))
                if len(edges) > 500000:   # cap for speed
                    return edges
    return edges


def load_beeline_yeast() -> set:
    path = NETWORK_DIR2 / "beeline_gsd_refnetwork.tsv"
    if not path.exists():
        return set()
    df = pd.read_csv(path, sep="\t", header=None, names=["a", "b"])
    return set(zip(df["a"].str.upper(), df["b"].str.upper()))


def pairs_to_label_matrix(pairs: set, hvg_symbols: np.ndarray) -> np.ndarray:
    hvg_set = {g: i for i, g in enumerate(np.char.upper(hvg_symbols.astype(str)))}
    n = len(hvg_symbols)
    mat = np.zeros((n, n), dtype=np.uint8)
    for a, b in pairs:
        if a in hvg_set and b in hvg_set:
            mat[hvg_set[a], hvg_set[b]] = 1
    return mat


def global_auroc(score_mat: np.ndarray, label_mat: np.ndarray) -> float:
    y = label_mat.flatten()
    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")
    return float(roc_auc_score(y, score_mat.flatten()))


def partial_corr_control_expression(score_mat: np.ndarray, label_mat: np.ndarray,
                                     corr_mat: np.ndarray) -> dict:
    """Partial-Spearman-style: compute Spearman(score, label) and
    Spearman(corr, label), then a partial residual approach.
    Returns a dict with raw AUROCs and the fraction of regulatory signal
    retained after residualising out the correlation baseline."""
    y = label_mat.flatten().astype(np.float32)
    s = score_mat.flatten().astype(np.float32)
    c = corr_mat.flatten().astype(np.float32)
    # Residualise s against c via OLS
    A = np.vstack([np.ones_like(c), c]).T
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    residual = s - A @ coef
    raw_auc = roc_auc_score(y, s)
    resid_auc = roc_auc_score(y, residual)
    frac = (resid_auc - 0.5) / max(raw_auc - 0.5, 1e-9)
    return {"raw_auroc": float(raw_auc), "residual_auroc": float(resid_auc),
            "fraction_retained": float(frac)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--phase0_dir", default="phase0")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    attention = np.load(base / args.phase0_dir / "attention.npy")  # (L, H, n, n)
    corr = np.load(base / args.phase0_dir / "corr_spearman.npy")    # (n, n)
    hvg = pd.read_csv(base / args.phase0_dir / "hvg_genes.tsv", sep="\t")
    hvg_sym = hvg["gene"].to_numpy()
    n_layers = attention.shape[0]

    print("[phase7] loading reference networks ...")
    references = {
        "TRRUST": load_trrust(),
        "DoRothEA_ABC": load_dorothea(confidence_levels=("A", "B", "C")),
        "DoRothEA_A_only": load_dorothea(confidence_levels=("A",)),
        "OmniPath_interactions": load_omnipath_interactions(),
        "OmniPath_intercell_cocategory": load_omnipath_intercell(),
        "BEeline_yeast_GSD": load_beeline_yeast(),
    }

    # Build label matrices
    label_mats = {}
    for name, pairs in references.items():
        mat = pairs_to_label_matrix(pairs, hvg_sym)
        label_mats[name] = mat
        print(f"[phase7] {name}: {len(pairs)} total pairs; "
              f"{int(mat.sum())} in HVG grid")

    # Per-layer attention layer-mean
    attn_L = attention.mean(axis=1)  # (L, n, n)

    # AUROC grid (layer × reference)
    grid_rows = []
    for L in range(n_layers):
        for ref_name, mat in label_mats.items():
            if mat.sum() == 0:
                continue
            grid_rows.append({
                "layer": L,
                "reference": ref_name,
                "n_pairs_in_grid": int(mat.sum()),
                "auroc_attn": global_auroc(attn_L[L], mat),
                "auroc_corr": global_auroc(corr, mat),
            })
    df = pd.DataFrame(grid_rows)
    df.to_csv(out / "layer_vs_reference_auroc.tsv", sep="\t", index=False)

    # Peak-layer per reference
    peak = (df.loc[df.groupby("reference")["auroc_attn"].idxmax()]
              [["reference", "layer", "n_pairs_in_grid", "auroc_attn", "auroc_corr"]]
              .reset_index(drop=True))
    peak.to_csv(out / "peak_layer_per_reference.tsv", sep="\t", index=False)

    # Partial correlation at peak attention layer (best regulatory) vs correlation
    peak_trrust_L = int(peak[peak["reference"] == "TRRUST"]["layer"].iloc[0]) \
                    if (peak["reference"] == "TRRUST").any() else 0
    partial = {}
    for ref_name, mat in label_mats.items():
        if mat.sum() == 0:
            continue
        partial[ref_name] = partial_corr_control_expression(
            attn_L[peak_trrust_L], mat, corr)

    # PPI vs regulation summary
    ppi_refs = ["OmniPath_interactions", "OmniPath_intercell_cocategory"]
    reg_refs = ["TRRUST", "DoRothEA_ABC", "DoRothEA_A_only"]
    ppi_peak_layer = {r: int(peak[peak["reference"] == r]["layer"].iloc[0])
                      for r in ppi_refs if (peak["reference"] == r).any()}
    reg_peak_layer = {r: int(peak[peak["reference"] == r]["layer"].iloc[0])
                      for r in reg_refs if (peak["reference"] == r).any()}

    report = {
        "n_layers": n_layers,
        "peak_layer_per_reference": peak.to_dict(orient="records"),
        "partial_residualisation_at_L" + str(peak_trrust_L): partial,
        "ppi_peak_layer": ppi_peak_layer,
        "regulatory_peak_layer": reg_peak_layer,
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2)[:4000])
    print(f"[phase7] DONE -> {out}")


if __name__ == "__main__":
    main()
