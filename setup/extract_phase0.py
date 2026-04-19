"""Phase 0a: AIDO.Cell-100M attention extraction on Replogle K562 controls.

Produces the model-agnostic artefacts required by Phases 1–5 of the
attention-GRN evaluation pipeline:

    phase0/
    ├── attention.npy                # (n_layers, n_heads, n_hvg, n_hvg) fp32
    ├── hvg_genes.tsv                # chosen HVG symbols + AIDO.Cell slot idx
    ├── gene_features.parquet        # mean/var/dropout/TF-out-degree per HVG
    ├── corr_spearman.npy            # (n_hvg, n_hvg) Spearman on same ctrls
    ├── ctrl_cell_ids.tsv            # cell barcodes used
    ├── ctrl_expression.npy          # (n_ctrl, n_hvg) log1p-normalised matrix
    │                                  (kept for Phases 1–3 covariate work)
    └── run_config.json              # all hyperparameters

Run with:
    source ~/venvs/aido-cell-100m/bin/activate
    python extract_phase0.py \
        --n_ctrl 500 --n_hvg 2000 \
        --out projects/aido-cell-100m/runs/attention-grn/phase0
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
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aido_adapter as aa

# --- Hard-coded dataset paths (see projects/aido-cell-100m/README.md) --------
BIOMECHINTERP = Path("/Volumes/Crucial X6/MacBook/biomechinterp")
K562_H5AD = BIOMECHINTERP / "biodyn-nmi-paper/src/02_cssi_method/crispri_validation/data/replogle_concat.h5ad"
TRRUST_TSV = BIOMECHINTERP / "biodyn-work/single_cell_mechinterp/external/networks/trrust_human.tsv"
AIDO_CKPT = Path("/Volumes/Crucial X6/MacBook/Code/biomi_automation/projects/aido-cell-100m/checkpoints/AIDO.Cell-100M-HF")
AIDO_GENE_LIST_TSV = Path("/Volumes/Crucial X6/MacBook/Code/biomi_automation/repos/ModelGenerator/huggingface/aido.cell/aido_cell/models/gene_lists/OS_scRNA_gene_index.19264.tsv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_ctrl", type=int, default=500,
                   help="Control cells to extract from (paper default 2000; we use 500 for compute budget)")
    p.add_argument("--n_hvg", type=int, default=2000,
                   help="Highly-variable gene count (evaluable HVGs = intersect with AIDO.Cell gene list)")
    p.add_argument("--cell_line", type=str, default="k562",
                   help="Cell line to filter K562 h5ad down to (replogle_concat has multiple lines)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu",
                   help="torch device (cpu|mps); MPS can crash on seq_len=19266 — default cpu")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--limit_cells", type=int, default=None,
                   help="Early-exit after this many forward passes (for smoke-testing)")
    return p.parse_args()


def spearman_matrix(X: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation between columns of X (shape n_cells, n_hvg).
    Returns (n_hvg, n_hvg) with 1s on the diagonal."""
    ranks = np.apply_along_axis(stats.rankdata, 0, X)   # (n_cells, n_hvg)
    ranks = (ranks - ranks.mean(axis=0)) / (ranks.std(axis=0) + 1e-12)
    n = ranks.shape[0]
    corr = (ranks.T @ ranks) / n
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def load_ctrl_subset(n_ctrl: int, cell_line_filter: str, seed: int):
    """Return (ctrl_adata_full_genes, perturbation_obs_df) where:
        - ctrl_adata_full_genes: AnnData of n_ctrl non-targeting cells, raw counts,
          all var genes kept (for downstream alignment)
        - perturbation_obs_df: obs table of the FULL dataset (for later DE calling)
    """
    print(f"[phase0] Loading {K562_H5AD}")
    t0 = time.time()
    a = sc.read_h5ad(K562_H5AD, backed="r")
    print(f"[phase0] Full shape: {a.shape}, obs cols: {list(a.obs.columns)}")

    obs = a.obs.copy()
    if "cell_line" in obs.columns:
        mask_line = obs["cell_line"].str.lower() == cell_line_filter.lower()
        print(f"[phase0] cell_line filter -> {mask_line.sum()} cells")
    else:
        mask_line = np.ones(len(obs), dtype=bool)

    is_ctrl = obs["gene"].astype(str) == "non-targeting"
    mask_ctrl = is_ctrl & mask_line
    ctrl_indices = np.where(mask_ctrl.values)[0]
    print(f"[phase0] {len(ctrl_indices)} candidate control cells")

    if len(ctrl_indices) < n_ctrl:
        raise RuntimeError(f"Only {len(ctrl_indices)} control cells, need {n_ctrl}")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(ctrl_indices, size=n_ctrl, replace=False)
    chosen.sort()

    ctrl_adata = a[chosen].to_memory()
    a.file.close()
    print(f"[phase0] Loaded {ctrl_adata.shape} control subset in {time.time()-t0:.1f}s")
    return ctrl_adata, obs


def load_aido_gene_list() -> np.ndarray:
    genes = pd.read_csv(AIDO_GENE_LIST_TSV, sep="\t")["gene_name"].to_numpy()
    assert len(genes) == 19264, f"AIDO.Cell gene list has {len(genes)} entries, expected 19264"
    return genes


def align_to_aido(ctrl_adata: ad.AnnData, aido_genes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (aligned_counts (n_cells, 19264), attention_mask (19264,))."""
    # Index genes by symbol
    src_genes = ctrl_adata.var_names.to_numpy()
    src_upper = np.char.upper(src_genes.astype(str))
    aido_upper = np.char.upper(aido_genes.astype(str))

    # Map: aido position -> src position (or -1 if absent)
    src_idx = {g: i for i, g in enumerate(src_upper)}
    src_pos = np.array([src_idx.get(g, -1) for g in aido_upper], dtype=np.int64)
    found = src_pos >= 0
    print(f"[phase0] {found.sum()} / {len(aido_upper)} AIDO.Cell genes present in ctrl data")

    X = ctrl_adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = X.astype(np.float32)

    aligned = np.zeros((X.shape[0], 19264), dtype=np.float32)
    aligned[:, found] = X[:, src_pos[found]]

    attention_mask = found.astype(np.float32)
    return aligned, attention_mask


def choose_hvgs_in_aido(aligned: np.ndarray, attn_mask: np.ndarray,
                        aido_genes: np.ndarray, n_hvg: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Run scanpy HVG on the aligned ctrl matrix, restricted to genes actually
    present (attn_mask == 1). Returns (hvg_positions_in_19264, hvg_symbols)."""
    # Normalize on a tiny adata
    tmp = ad.AnnData(X=aligned.astype(np.float32))
    tmp.var_names = aido_genes
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    # Restrict HVG search to genes actually present (mask==1)
    present_positions = np.where(attn_mask > 0)[0]
    sub = tmp[:, present_positions]
    sc.pp.highly_variable_genes(sub, n_top_genes=min(n_hvg, sub.shape[1]),
                                 flavor="seurat", subset=False)
    hv_flags_in_sub = sub.var["highly_variable"].values
    hvg_positions = present_positions[hv_flags_in_sub]
    hvg_positions.sort()
    hvg_symbols = aido_genes[hvg_positions]
    print(f"[phase0] HVG: {len(hvg_positions)} genes (requested {n_hvg}, "
          f"restricted to {len(present_positions)} evaluable)")
    return hvg_positions.astype(np.int64), hvg_symbols


def compute_gene_features(aligned: np.ndarray, attn_mask: np.ndarray,
                          hvg_positions: np.ndarray, hvg_symbols: np.ndarray,
                          trrust_tf_out_degree: dict) -> pd.DataFrame:
    """Compute mean / variance / dropout rate / TF out-degree per HVG.

    Uses the *raw* (pre-normalisation) counts from aligned[:, hvg_positions].
    """
    X_hvg = aligned[:, hvg_positions]
    mean = X_hvg.mean(axis=0)
    var = X_hvg.var(axis=0, ddof=1) if X_hvg.shape[0] > 1 else np.zeros_like(mean)
    nz = (X_hvg > 0).mean(axis=0)
    dropout = 1.0 - nz
    tf_od = np.array([trrust_tf_out_degree.get(str(g).upper(), 0) for g in hvg_symbols],
                     dtype=np.float32)
    df = pd.DataFrame({
        "gene": hvg_symbols,
        "aido_slot": hvg_positions,
        "mean_expression": mean,
        "variance": var,
        "dropout_rate": dropout,
        "one_minus_dropout": nz,
        "tf_out_degree": tf_od,
    })
    return df


def load_trrust_out_degree() -> dict:
    df = pd.read_csv(TRRUST_TSV, sep="\t", header=None,
                      names=["tf", "target", "mode", "pmid"])
    df["tf"] = df["tf"].str.upper()
    return df["tf"].value_counts().to_dict()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[phase0] args: {vars(args)}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- Data loading ----
    ctrl_adata, _obs_full = load_ctrl_subset(args.n_ctrl, args.cell_line, args.seed)
    aido_genes = load_aido_gene_list()
    aligned, attn_mask_np = align_to_aido(ctrl_adata, aido_genes)  # (n, 19264)
    hvg_pos, hvg_sym = choose_hvgs_in_aido(aligned, attn_mask_np, aido_genes,
                                            args.n_hvg, args.seed)

    # ---- Gene-level feature table ----
    trrust_od = load_trrust_out_degree()
    gene_feat = compute_gene_features(aligned, attn_mask_np, hvg_pos, hvg_sym, trrust_od)
    gene_feat.to_parquet(out / "gene_features.parquet")
    print(f"[phase0] wrote gene_features.parquet ({len(gene_feat)} rows)")

    # ---- Spearman correlation baseline on same cells, HVG x HVG ----
    # Use log1p(CP10K) normalised expression for correlation (consistent with scanpy default).
    X_for_corr = aligned[:, hvg_pos].astype(np.float32)
    total = X_for_corr.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    Xn = np.log1p(X_for_corr / X_for_corr.sum(axis=1, keepdims=True).clip(min=1) * 1e4)
    print(f"[phase0] computing Spearman on {Xn.shape} ...")
    corr = spearman_matrix(Xn)
    np.save(out / "corr_spearman.npy", corr)
    np.save(out / "ctrl_expression.npy", Xn)
    pd.DataFrame({"cell_barcode": ctrl_adata.obs_names}).to_csv(out / "ctrl_cell_ids.tsv",
                                                                 sep="\t", index=False)
    pd.DataFrame({"aido_slot": hvg_pos, "gene": hvg_sym}).to_csv(out / "hvg_genes.tsv",
                                                                  sep="\t", index=False)
    print(f"[phase0] wrote corr_spearman.npy, ctrl_expression.npy, hvg_genes.tsv")

    # ---- AIDO.Cell forward passes + attention capture ----
    print(f"[phase0] Loading AIDO.Cell from {AIDO_CKPT}")
    model, config = aa.load_aido_cell(str(AIDO_CKPT), dtype=torch.float32, device=args.device)
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads
    print(f"[phase0] Model: {n_layers} layers x {n_heads} heads, hidden {config.hidden_size}")

    aa.set_capture(hvg_pos, n_layers=n_layers, n_heads=n_heads, enabled=True)

    n_run = args.limit_cells if args.limit_cells is not None else args.n_ctrl
    print(f"[phase0] Running {n_run} forward passes on device={args.device} ...")
    t0 = time.time()
    aa.run_forward_collect(model, aligned[:n_run], attn_mask_np, device=args.device)
    dt = time.time() - t0
    print(f"[phase0] forward loop done in {dt:.1f}s ({dt/n_run:.2f}s/cell)")

    attn = aa.finalize_buffer()    # (L, H, n_hvg, n_hvg) fp32
    print(f"[phase0] attention tensor shape: {tuple(attn.shape)}, "
          f"row-sum sanity (should be ≤ 1, since cols are HVG subset): "
          f"{float(attn[0,0].sum(-1).mean()):.4f}")

    np.save(out / "attention.npy", attn.numpy())
    print(f"[phase0] wrote attention.npy")

    with open(out / "run_config.json", "w") as fh:
        json.dump({
            "args": vars(args),
            "n_layers": n_layers,
            "n_heads": n_heads,
            "hidden_size": config.hidden_size,
            "max_position_embeddings": config.max_position_embeddings,
            "n_hvg": len(hvg_pos),
            "n_cells_forward": n_run,
            "forward_seconds": dt,
            "ckpt": str(AIDO_CKPT),
            "dataset": str(K562_H5AD),
        }, fh, indent=2)
    print(f"[phase0] DONE -> {out}")


if __name__ == "__main__":
    main()
