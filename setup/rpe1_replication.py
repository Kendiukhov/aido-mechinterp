"""Cross-context replication on Replogle RPE1 (Phase 5 entry).

Re-runs Phase 0a + Phase 1 + Phase 2 logic on the Replogle RPE1 CRISPRi
dataset instead of K562. Writes a separate phase0_rpe1/ directory and a
summary comparing the two contexts.

Invocation:
    python rpe1_replication.py --n_ctrl 100 --out runs/attention-grn/rpe1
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
import anndata as ad
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aido_adapter as aa
from extract_phase0 import (
    load_aido_gene_list, align_to_aido, choose_hvgs_in_aido,
    compute_gene_features, load_trrust_out_degree, spearman_matrix,
    AIDO_CKPT,
)

RPE1_H5AD = Path("/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-nmi-paper/results/round13_non_k562_replication/data/ReplogleWeissman2022_rpe1.h5ad")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_ctrl", type=int, default=100)
    p.add_argument("--n_hvg", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--out", type=str, required=True)
    return p.parse_args()


def load_rpe1_ctrl_subset(n_ctrl: int, seed: int):
    print(f"[rpe1] loading {RPE1_H5AD}")
    a = sc.read_h5ad(RPE1_H5AD, backed="r")
    print(f"[rpe1] shape={a.shape} obs_cols={list(a.obs.columns)}")

    # Find the perturbation column and control class
    # Replogle RPE1 uses 'gene' or similar for perturbation; 'non-targeting' for controls
    for c in ("gene", "perturbation", "target_gene", "gene_name"):
        if c in a.obs.columns:
            pert_col = c
            break
    else:
        raise RuntimeError(f"Can't find perturbation column in {list(a.obs.columns)}")
    print(f"[rpe1] using pert column '{pert_col}'")

    pert_vals = a.obs[pert_col].astype(str).to_numpy()
    ctrl_mask = (pert_vals == "non-targeting") | (pert_vals == "control") | (pert_vals == "NTC")
    ctrl_indices = np.where(ctrl_mask)[0]
    print(f"[rpe1] {len(ctrl_indices)} control cells")
    if len(ctrl_indices) < n_ctrl:
        raise RuntimeError(f"Only {len(ctrl_indices)} RPE1 controls, need {n_ctrl}")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(ctrl_indices, size=n_ctrl, replace=False)
    chosen.sort()
    ctrl_adata = a[chosen].to_memory()
    a.file.close()
    return ctrl_adata, pert_col


def main():
    args = parse_args()
    out = Path(args.out)
    phase0 = out / "phase0_rpe1"
    phase0.mkdir(parents=True, exist_ok=True)

    ctrl_adata, pert_col = load_rpe1_ctrl_subset(args.n_ctrl, args.seed)
    aido_genes = load_aido_gene_list()
    aligned, attn_mask = align_to_aido(ctrl_adata, aido_genes)
    hvg_pos, hvg_sym = choose_hvgs_in_aido(aligned, attn_mask, aido_genes,
                                            args.n_hvg, args.seed)

    trrust_od = load_trrust_out_degree()
    gene_feat = compute_gene_features(aligned, attn_mask, hvg_pos, hvg_sym, trrust_od)
    gene_feat.to_parquet(phase0 / "gene_features.parquet")

    Xe = aligned[:, hvg_pos].astype(np.float32)
    total = Xe.sum(axis=1, keepdims=True).clip(min=1)
    Xn = np.log1p(Xe / total * 1e4)
    corr = spearman_matrix(Xn)
    np.save(phase0 / "corr_spearman.npy", corr)
    np.save(phase0 / "ctrl_expression.npy", Xn)
    pd.DataFrame({"cell_barcode": ctrl_adata.obs_names}).to_csv(phase0 / "ctrl_cell_ids.tsv", sep="\t", index=False)
    pd.DataFrame({"aido_slot": hvg_pos, "gene": hvg_sym}).to_csv(phase0 / "hvg_genes.tsv", sep="\t", index=False)

    model, config = aa.load_aido_cell(str(AIDO_CKPT), dtype=torch.float16, device=args.device)
    aa.set_capture(hvg_pos, n_layers=config.num_hidden_layers,
                   n_heads=config.num_attention_heads, enabled=True)
    t0 = time.time()
    aa.run_forward_collect(model, aligned, attn_mask, device=args.device,
                           dtype=torch.float16)
    dt = time.time() - t0
    attn = aa.finalize_buffer()
    np.save(phase0 / "attention.npy", attn.numpy())
    with open(phase0 / "run_config.json", "w") as fh:
        json.dump({"args": vars(args), "n_layers": config.num_hidden_layers,
                   "n_heads": config.num_attention_heads,
                   "n_hvg": len(hvg_pos), "forward_seconds": dt,
                   "dataset": str(RPE1_H5AD)}, fh, indent=2)
    print(f"[rpe1] Phase 0 done in {dt:.0f}s -> {phase0}")


if __name__ == "__main__":
    main()
