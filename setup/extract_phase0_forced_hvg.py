"""Phase 8h-companion: Phase 0a variant that force-includes perturbation genes in HVG.

Same extraction pipeline as extract_phase0.py, except the HVG selection is:
    (1) find all perturbation target genes in the dataset (from obs.gene that
        have ≥ min_pert_cells cells each)
    (2) include all such genes that are in AIDO.Cell's 19,264-gene list
    (3) fill the remaining HVG budget with top-variable non-perturbation
        genes, up to --n_hvg total

This mirrors the paper's RPE1 protocol (3,309 HVGs with all perturbation
genes force-included) and lets us run the HVG-protocol-confound test
(Phase 8h) by comparing restricted (current) vs forced (this script)
runs under Phase 1 / Phase 2 evaluation.

Outputs are written to a separate phase0_forced/ directory so both
protocols can coexist.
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
    K562_H5AD, AIDO_CKPT, TRRUST_TSV,
    load_aido_gene_list, align_to_aido,
    compute_gene_features, load_trrust_out_degree, spearman_matrix,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset_path", required=True)
    p.add_argument("--cell_line", default="rpe1")
    p.add_argument("--n_ctrl", type=int, default=50)
    p.add_argument("--n_hvg_total", type=int, default=2000,
                   help="HVG budget; paper uses 3,309 for RPE1 with forced perts")
    p.add_argument("--min_pert_cells", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", required=True)
    return p.parse_args()


def load_ctrl_and_pert_names(dataset_path: Path, cell_line: str, n_ctrl: int,
                              min_pert_cells: int, seed: int):
    a = sc.read_h5ad(dataset_path, backed="r")
    obs = a.obs.copy()
    if "cell_line" in obs.columns:
        mask_line = obs["cell_line"].astype(str).str.lower() == cell_line.lower()
    else:
        mask_line = np.ones(len(obs), dtype=bool)
    obs_line = obs.loc[mask_line.values]

    is_ctrl = obs_line["gene"].astype(str) == "non-targeting"
    ctrl_indices = np.where(mask_line.values)[0][is_ctrl.values]
    print(f"[forced_hvg] {len(ctrl_indices)} candidate control cells")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(ctrl_indices, size=n_ctrl, replace=False)
    chosen.sort()
    ctrl_adata = a[chosen].to_memory()

    pert_counts = obs_line[~is_ctrl].groupby("gene").size()
    pert_counts = pert_counts[pert_counts >= min_pert_cells]
    pert_genes = np.asarray([str(g).upper() for g in pert_counts.index])
    a.file.close()
    return ctrl_adata, pert_genes


def choose_hvg_forced(aligned: np.ndarray, attn_mask: np.ndarray,
                      aido_genes: np.ndarray, pert_gene_symbols: np.ndarray,
                      n_hvg_total: int) -> tuple[np.ndarray, np.ndarray]:
    aido_upper = np.char.upper(aido_genes.astype(str))
    aido_set = {g: i for i, g in enumerate(aido_upper)}

    forced_positions = np.array(
        [aido_set[g] for g in pert_gene_symbols if g in aido_set], dtype=np.int64)
    # Only those that are actually present (mask > 0)
    forced_positions = forced_positions[attn_mask[forced_positions] > 0]
    print(f"[forced_hvg] {len(forced_positions)} perturbation genes force-included")

    # Variability of each present gene
    present_positions = np.where(attn_mask > 0)[0]
    tmp = ad.AnnData(X=aligned.astype(np.float32))
    tmp.var_names = aido_genes
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sub = tmp[:, present_positions]
    sc.pp.highly_variable_genes(sub, n_top_genes=len(present_positions),
                                 flavor="seurat", subset=False)
    disp = sub.var["dispersions_norm"].fillna(-np.inf).to_numpy()
    # Rank non-forced genes by dispersion
    non_forced = np.setdiff1d(present_positions, forced_positions)
    non_forced_disp = disp[np.searchsorted(present_positions, non_forced)]
    order = non_forced[np.argsort(-non_forced_disp)]

    remaining_budget = max(0, n_hvg_total - len(forced_positions))
    fill = order[:remaining_budget]
    hvg_positions = np.sort(np.unique(np.concatenate([forced_positions, fill])))
    hvg_symbols = aido_genes[hvg_positions]
    print(f"[forced_hvg] final HVG: {len(hvg_positions)} = "
          f"{len(forced_positions)} forced perts + {len(fill)} top-variable fill")
    return hvg_positions.astype(np.int64), hvg_symbols


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ctrl_adata, pert_names = load_ctrl_and_pert_names(
        Path(args.dataset_path), args.cell_line, args.n_ctrl,
        args.min_pert_cells, args.seed)
    aido_genes = load_aido_gene_list()
    aligned, attn_mask = align_to_aido(ctrl_adata, aido_genes)

    hvg_pos, hvg_sym = choose_hvg_forced(aligned, attn_mask, aido_genes,
                                          pert_names, args.n_hvg_total)

    trrust_od = load_trrust_out_degree()
    gene_feat = compute_gene_features(aligned, attn_mask, hvg_pos, hvg_sym, trrust_od)
    gene_feat.to_parquet(out / "gene_features.parquet")

    # Spearman + expression cache
    X_hvg = aligned[:, hvg_pos].astype(np.float32)
    total = X_hvg.sum(axis=1, keepdims=True).clip(min=1)
    Xn = np.log1p(X_hvg / total * 1e4)
    corr = spearman_matrix(Xn)
    np.save(out / "corr_spearman.npy", corr)
    np.save(out / "ctrl_expression.npy", Xn)
    pd.DataFrame({"cell_barcode": ctrl_adata.obs_names}).to_csv(
        out / "ctrl_cell_ids.tsv", sep="\t", index=False)
    pd.DataFrame({"aido_slot": hvg_pos, "gene": hvg_sym}).to_csv(
        out / "hvg_genes.tsv", sep="\t", index=False)

    model, config = aa.load_aido_cell(str(AIDO_CKPT), dtype=torch.float16,
                                       device=args.device)
    aa.set_capture(hvg_pos, n_layers=config.num_hidden_layers,
                   n_heads=config.num_attention_heads, enabled=True)

    t0 = time.time()
    aa.run_forward_collect(model, aligned, attn_mask, device=args.device,
                           dtype=torch.float16)
    dt = time.time() - t0
    attn = aa.finalize_buffer()
    np.save(out / "attention.npy", attn.numpy())

    with open(out / "run_config.json", "w") as fh:
        json.dump({"args": vars(args), "n_layers": config.num_hidden_layers,
                   "n_heads": config.num_attention_heads,
                   "n_hvg": len(hvg_pos),
                   "n_forced_perts": int(len(hvg_pos) -
                                         (args.n_hvg_total - len(hvg_pos) + len(hvg_pos))),
                   "forward_seconds": dt,
                   "dataset": args.dataset_path},
                  fh, indent=2)
    print(f"[forced_hvg] DONE ({dt:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
