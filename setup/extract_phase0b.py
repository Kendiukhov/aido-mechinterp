"""Phase 0b: value-weighted context extraction.

Reuses the aligned ctrl cells from Phase 0a's output directory. Runs
forward passes with the adapter configured to capture per-head per-layer
mean context vectors at HVG positions (A_vh). Then computes pairwise
cosine-similarity edges from those context vectors.

Outputs under <out>:
    vw_context.npy          (n_layers, n_heads, n_hvg, head_dim) fp32
    vw_edges.npy            (n_layers, n_heads, n_hvg, n_hvg) fp32 cosine-sim
    vw_edges_layer_mean.npy (n_layers, n_hvg, n_hvg) — mean over heads
    run_config.json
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
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aido_adapter as aa
from extract_phase0 import AIDO_CKPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase0_dir", required=True)
    p.add_argument("--dataset_path", required=True)
    p.add_argument("--cell_line", default="k562")
    p.add_argument("--n_ctrl", type=int, default=50)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", required=True)
    return p.parse_args()


def reload_aligned_counts(phase0_dir: Path, dataset_path: Path, cell_line: str,
                           n_ctrl: int, aido_genes: np.ndarray):
    """Reload the same n_ctrl control cells that Phase 0a used."""
    import scanpy as sc
    import anndata as ad

    ctrl_ids = pd.read_csv(phase0_dir / "ctrl_cell_ids.tsv", sep="\t")["cell_barcode"].to_numpy()
    print(f"[phase0b] Loading {dataset_path}")
    a = sc.read_h5ad(dataset_path, backed="r")
    idx_map = {b: i for i, b in enumerate(a.obs_names)}
    rows = np.array([idx_map[b] for b in ctrl_ids if b in idx_map], dtype=np.int64)
    rows.sort()
    ctrl_adata = a[rows].to_memory()
    a.file.close()
    print(f"[phase0b] Reloaded {ctrl_adata.shape} cells")

    # Align to AIDO.Cell gene order
    src_up = np.char.upper(ctrl_adata.var_names.to_numpy().astype(str))
    aido_up = np.char.upper(aido_genes.astype(str))
    src_idx = {g: i for i, g in enumerate(src_up)}
    src_pos = np.array([src_idx.get(g, -1) for g in aido_up], dtype=np.int64)
    found = src_pos >= 0

    X = ctrl_adata.X
    if hasattr(X, "toarray"): X = X.toarray()
    X = X.astype(np.float32)
    aligned = np.zeros((X.shape[0], 19264), dtype=np.float32)
    aligned[:, found] = X[:, src_pos[found]]
    attn_mask = found.astype(np.float32)
    return aligned, attn_mask


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Rows of X → pairwise cosine similarity. Returns (n, n)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)
    Xn = X / norms
    return (Xn @ Xn.T).astype(np.float32)


def main():
    args = parse_args()
    phase0 = Path(args.phase0_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    hvg = pd.read_csv(phase0 / "hvg_genes.tsv", sep="\t")
    hvg_pos = hvg["aido_slot"].astype(int).to_numpy()
    n_hvg = len(hvg_pos)
    print(f"[phase0b] reusing {n_hvg} HVG positions from {phase0}")

    # Load the AIDO.Cell gene list
    from extract_phase0 import load_aido_gene_list
    aido_genes = load_aido_gene_list()

    aligned, attn_mask = reload_aligned_counts(phase0, Path(args.dataset_path),
                                                args.cell_line, args.n_ctrl,
                                                aido_genes)

    # Load model
    model, config = aa.load_aido_cell(str(AIDO_CKPT), dtype=torch.float16,
                                       device=args.device)
    head_dim = config.hidden_size // config.num_attention_heads
    print(f"[phase0b] model: {config.num_hidden_layers} L × {config.num_attention_heads} H, head_dim={head_dim}")

    # Enable VW capture AND regular attention capture
    aa.set_vw_capture(enabled=True, head_dim=head_dim)
    aa.set_capture(hvg_pos, n_layers=config.num_hidden_layers,
                   n_heads=config.num_attention_heads, enabled=True)

    t0 = time.time()
    n_run = aligned.shape[0]
    aa.run_forward_collect(model, aligned[:n_run], attn_mask, device=args.device,
                           dtype=torch.float16)
    dt = time.time() - t0
    print(f"[phase0b] forward loop done in {dt:.0f}s ({dt/n_run:.1f}s/cell)")

    # Finalise both buffers
    attn = aa.finalize_buffer()           # (L, H, n_hvg, n_hvg)
    vw_context = aa.finalize_vw_buffer()  # (L, H, n_hvg, head_dim)
    print(f"[phase0b] attn: {tuple(attn.shape)}, vw_context: {tuple(vw_context.shape)}")

    np.save(out / "attention.npy", attn.numpy())
    np.save(out / "vw_context.npy", vw_context.numpy())

    # Compute cosine-similarity edges per head, per layer
    L, H = vw_context.shape[:2]
    vw_edges = np.zeros((L, H, n_hvg, n_hvg), dtype=np.float32)
    for l in range(L):
        for h in range(H):
            vw_edges[l, h] = cosine_similarity_matrix(vw_context[l, h].numpy())
    np.save(out / "vw_edges.npy", vw_edges)
    np.save(out / "vw_edges_layer_mean.npy", vw_edges.mean(axis=1))

    with open(out / "run_config.json", "w") as fh:
        json.dump({"args": vars(args),
                   "n_layers": L, "n_heads": H, "head_dim": head_dim,
                   "n_hvg": n_hvg, "n_cells": n_run,
                   "forward_seconds": dt}, fh, indent=2)
    print(f"[phase0b] DONE -> {out}")


if __name__ == "__main__":
    main()
