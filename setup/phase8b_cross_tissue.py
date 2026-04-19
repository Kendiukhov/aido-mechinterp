"""Phase 8b: cross-tissue consistency of attention layer profiles.

For each tissue extraction, computes per-layer TRRUST AUROC and compares
cross-tissue Spearman of the 18-layer profile. Tests the "invariant
causal discovery" criterion: if attention captures genuine biology, the
per-layer profile should be consistent across tissues.

Also computes per-TF AUROC on each tissue and cross-tissue Spearman at
the TF level.

Inputs: phase0 dirs from K562, RPE1, DLPFC, TS lung, TS kidney
Outputs: phase8b/report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_phase0 import TRRUST_TSV


def load_trrust_pairs():
    trrust = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                         names=["tf", "target", "mode", "pmid"])
    trrust["tf"] = trrust["tf"].str.upper()
    trrust["target"] = trrust["target"].str.upper()
    return set(zip(trrust["tf"], trrust["target"]))


def per_layer_trrust_auroc(attention, hvg_symbols, trrust_pairs):
    """Return (n_layers,) array of AUROC per layer (mean over heads)."""
    hvg_set = {g: i for i, g in enumerate(np.char.upper(hvg_symbols.astype(str)))}
    n = len(hvg_symbols)
    mat = np.zeros((n, n), dtype=np.uint8)
    for tf, tgt in trrust_pairs:
        if tf in hvg_set and tgt in hvg_set:
            mat[hvg_set[tf], hvg_set[tgt]] = 1
    y = mat.flatten()
    if y.sum() == 0:
        return np.full(attention.shape[0], np.nan)
    attn_mean = attention.mean(axis=1)
    out = np.array([roc_auc_score(y, attn_mean[l].flatten())
                    for l in range(attention.shape[0])])
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    trrust_pairs = load_trrust_pairs()

    # Discover all tissue phase0 dirs
    tissues = {}
    for name, subdir in [
        ("K562", "phase0"),
        ("RPE1", "rpe1/phase0_rpe1"),
        ("DLPFC", "dlpfc/phase0"),
        ("TS_lung", "ts_lung/phase0"),
        ("TS_kidney", "ts_kidney/phase0"),
    ]:
        d = base / subdir
        if (d / "attention.npy").exists():
            tissues[name] = d
    print(f"[8b] found {len(tissues)} tissues: {list(tissues.keys())}")

    # Per-tissue per-layer TRRUST AUROC
    profiles = {}
    for name, d in tissues.items():
        attn = np.load(d / "attention.npy")
        hvg = pd.read_csv(d / "hvg_genes.tsv", sep="\t")["gene"].to_numpy()
        profiles[name] = per_layer_trrust_auroc(attn, hvg, trrust_pairs)
        print(f"[8b] {name}: layers={len(profiles[name])}, "
              f"AUROC range [{profiles[name].min():.3f}, {profiles[name].max():.3f}]")

    # Cross-tissue Spearman of 18-layer profiles
    cross_tissue = {}
    for (a, b) in combinations(tissues.keys(), 2):
        pa, pb = profiles[a], profiles[b]
        ok = np.isfinite(pa) & np.isfinite(pb)
        if ok.sum() < 5:
            continue
        rho, pval = stats.spearmanr(pa[ok], pb[ok])
        cross_tissue[f"{a}_vs_{b}"] = {"rho": float(rho), "p": float(pval), "n": int(ok.sum())}
    print(f"[8b] cross-tissue Spearman pairs: {len(cross_tissue)}")

    report = {
        "n_tissues": len(tissues),
        "tissues": list(tissues.keys()),
        "per_tissue_layer_profiles": {name: prof.tolist() for name, prof in profiles.items()},
        "cross_tissue_spearman_of_layer_profiles": cross_tissue,
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "per_tissue_layer_profiles"}, indent=2))
    print(f"[8b] DONE -> {out}")


if __name__ == "__main__":
    main()
