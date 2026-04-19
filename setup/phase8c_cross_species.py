"""Phase 8c: cross-species ortholog transfer audit.

Compares per-TF attention AUROC between human lung (Tabula Sapiens) and
mouse lung (Krasnow Smart-seq2). Both h5ad files have gene symbols mapped
to human orthologs (via CELLxGENE / scperturb conventions), so we compare
directly via uppercase symbol matching.

Paper reference: Geneformer V2-316M gives Spearman ρ = 0.743 for per-TF
attention AUROC between human and mouse lung, with sign agreement 88.6%.

Inputs: ts_lung/phase0/ and mouse_lung/phase0/
Outputs: phase8c/report.json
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


def per_tf_auroc(attention, hvg_symbols, trrust_pairs):
    """Per-TF AUROC: for each TF in the HVG set that has ≥1 TRRUST target
    also in HVG, compute the AUROC of attention[tf, :] for predicting
    TRRUST targets. Returns dict[tf_symbol → auroc]."""
    hvg_set = {g: i for i, g in enumerate(np.char.upper(hvg_symbols.astype(str)))}
    n = len(hvg_symbols)
    attn_mean = attention.mean(axis=1)  # (L, n, n) → use best layer
    # Use the layer with highest GLOBAL TRRUST AUROC
    mat = np.zeros((n, n), dtype=np.uint8)
    for tf, tgt in trrust_pairs:
        if tf in hvg_set and tgt in hvg_set:
            mat[hvg_set[tf], hvg_set[tgt]] = 1
    y_flat = mat.flatten()
    if y_flat.sum() == 0:
        return {}
    layer_aucs = [roc_auc_score(y_flat, attn_mean[l].flatten()) for l in range(attn_mean.shape[0])]
    best_L = int(np.argmax(layer_aucs))

    tf_aurocs = {}
    for tf, tgt in trrust_pairs:
        if tf not in hvg_set:
            continue
        tf_idx = hvg_set[tf]
        if mat[tf_idx].sum() == 0:
            continue
        if tf in tf_aurocs:
            continue  # already computed
        y_row = mat[tf_idx]
        if y_row.sum() == y_row.size or y_row.sum() == 0:
            continue
        tf_aurocs[tf] = float(roc_auc_score(y_row, attn_mean[best_L, tf_idx]))
    return tf_aurocs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human_lung_phase0", required=True)
    p.add_argument("--mouse_lung_phase0", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    trrust_pairs = set(zip(trrust["tf"], trrust["target"]))

    # Human lung
    h_attn = np.load(Path(args.human_lung_phase0) / "attention.npy")
    h_hvg = pd.read_csv(Path(args.human_lung_phase0) / "hvg_genes.tsv", sep="\t")["gene"].to_numpy()
    h_tf_auroc = per_tf_auroc(h_attn, h_hvg, trrust_pairs)
    print(f"[8c] human lung: {len(h_tf_auroc)} TFs with AUROC")

    # Mouse lung
    m_attn = np.load(Path(args.mouse_lung_phase0) / "attention.npy")
    m_hvg = pd.read_csv(Path(args.mouse_lung_phase0) / "hvg_genes.tsv", sep="\t")["gene"].to_numpy()
    m_tf_auroc = per_tf_auroc(m_attn, m_hvg, trrust_pairs)
    print(f"[8c] mouse lung: {len(m_tf_auroc)} TFs with AUROC")

    # Common TFs
    common = sorted(set(h_tf_auroc.keys()) & set(m_tf_auroc.keys()))
    print(f"[8c] common TFs: {len(common)}")

    if len(common) < 5:
        report = {"error": f"Only {len(common)} common TFs — too few for cross-species comparison"}
        with open(out / "report.json", "w") as fh:
            json.dump(report, fh, indent=2)
        print(json.dumps(report, indent=2))
        return

    h_vec = np.array([h_tf_auroc[tf] for tf in common])
    m_vec = np.array([m_tf_auroc[tf] for tf in common])

    rho, pval = stats.spearmanr(h_vec, m_vec)
    sign_agree = float(np.mean(np.sign(h_vec - 0.5) == np.sign(m_vec - 0.5)))

    # Top-100 fold enrichment (fraction of top-100 human TFs that also appear in top-100 mouse)
    n_top = min(100, len(common) // 2)
    h_rank = np.argsort(-h_vec)
    m_rank = np.argsort(-m_vec)
    h_top = set(np.array(common)[h_rank[:n_top]])
    m_top = set(np.array(common)[m_rank[:n_top]])
    overlap = len(h_top & m_top)
    expected = n_top ** 2 / len(common)
    fold_enrichment = overlap / max(expected, 1e-9)

    per_tf = pd.DataFrame({"tf": common, "human_auroc": h_vec, "mouse_auroc": m_vec})
    per_tf.to_csv(out / "per_tf_cross_species.tsv", sep="\t", index=False)

    report = {
        "n_common_tfs": len(common),
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "sign_agreement_vs_0.5": sign_agree,
        "top_n": n_top,
        "top_n_overlap": overlap,
        "top_n_fold_enrichment": fold_enrichment,
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[8c] DONE -> {out}")


if __name__ == "__main__":
    main()
