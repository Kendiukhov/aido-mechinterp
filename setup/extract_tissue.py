"""Generic Phase 0a extraction on any single-cell / spatial h5ad.

Extracts AIDO.Cell attention + Spearman correlation + gene features from
an arbitrary tissue dataset. Used for Phase 6 (CSSI on DLPFC), Phase 8b
(cross-tissue), and Phase 8c (cross-species via mouse lung).

Usage:
    python extract_tissue.py \\
        --dataset /path/to.h5ad \\
        --n_cells 50 --n_hvg 2000 --device mps \\
        --out runs/attention-grn/dlpfc/phase0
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
    AIDO_CKPT, TRRUST_TSV,
    load_aido_gene_list, align_to_aido, choose_hvgs_in_aido,
    compute_gene_features, load_trrust_out_degree, spearman_matrix,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, nargs="+",
                   help="One or more h5ad files (will be concatenated)")
    p.add_argument("--n_cells", type=int, default=50)
    p.add_argument("--n_hvg", type=int, default=2000)
    p.add_argument("--gene_col", default=None,
                   help="var column holding gene symbols (if var_names are Ensembl IDs). "
                        "E.g. 'feature_name' for Tabula Sapiens.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load and optionally concatenate multiple h5ad files
    adatas = []
    for p in args.dataset:
        print(f"[tissue] loading {p}")
        a = sc.read_h5ad(p)
        adatas.append(a)
    if len(adatas) > 1:
        adata = ad.concat(adatas, join="inner")
        print(f"[tissue] concatenated: {adata.shape}")
    else:
        adata = adatas[0]
    print(f"[tissue] shape: {adata.shape}")

    # If gene_col specified, rename var_names to gene symbols
    if args.gene_col and args.gene_col in adata.var.columns:
        adata.var_names = adata.var[args.gene_col].astype(str).to_numpy()
        adata.var_names_make_unique()
        print(f"[tissue] renamed var_names from '{args.gene_col}': {adata.var_names[:3].tolist()}")

    # Subsample cells
    rng = np.random.default_rng(args.seed)
    if adata.n_obs > args.n_cells:
        idx = rng.choice(adata.n_obs, size=args.n_cells, replace=False)
        idx.sort()
        adata = adata[idx].copy()
    print(f"[tissue] using {adata.n_obs} cells")

    # Align to AIDO.Cell gene list
    aido_genes = load_aido_gene_list()
    aligned, attn_mask = align_to_aido(adata, aido_genes)
    hvg_pos, hvg_sym = choose_hvgs_in_aido(aligned, attn_mask, aido_genes,
                                            args.n_hvg, args.seed)

    # Gene features
    trrust_od = load_trrust_out_degree()
    gene_feat = compute_gene_features(aligned, attn_mask, hvg_pos, hvg_sym, trrust_od)
    gene_feat.to_parquet(out / "gene_features.parquet")

    # Spearman correlation on same cells
    X_hvg = aligned[:, hvg_pos].astype(np.float32)
    total = X_hvg.sum(axis=1, keepdims=True).clip(min=1)
    Xn = np.log1p(X_hvg / total * 1e4)
    corr = spearman_matrix(Xn)
    np.save(out / "corr_spearman.npy", corr)
    np.save(out / "ctrl_expression.npy", Xn)
    pd.DataFrame({"cell_barcode": adata.obs_names}).to_csv(out / "ctrl_cell_ids.tsv", sep="\t", index=False)
    pd.DataFrame({"aido_slot": hvg_pos, "gene": hvg_sym}).to_csv(out / "hvg_genes.tsv", sep="\t", index=False)

    # AIDO.Cell forward passes
    model, config = aa.load_aido_cell(str(AIDO_CKPT), dtype=torch.float16, device=args.device)
    aa.set_capture(hvg_pos, n_layers=config.num_hidden_layers,
                   n_heads=config.num_attention_heads, enabled=True)
    t0 = time.time()
    aa.run_forward_collect(model, aligned, attn_mask, device=args.device, dtype=torch.float16)
    dt = time.time() - t0
    attn = aa.finalize_buffer()
    np.save(out / "attention.npy", attn.numpy())

    with open(out / "run_config.json", "w") as fh:
        json.dump({"args": {k: (v if not isinstance(v, list) else v) for k, v in vars(args).items()},
                   "n_layers": config.num_hidden_layers,
                   "n_heads": config.num_attention_heads,
                   "n_hvg": len(hvg_pos), "n_cells": adata.n_obs,
                   "forward_seconds": dt}, fh, indent=2)
    print(f"[tissue] DONE ({dt:.0f}s, {dt/adata.n_obs:.1f}s/cell) -> {out}")


if __name__ == "__main__":
    main()
