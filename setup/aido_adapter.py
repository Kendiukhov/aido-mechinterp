"""AIDO.Cell-100M adapter for the attention-GRN extraction pipeline.

What this module does:
  1. Monkey-patches CellFoundationAttention so it uses the standard softmax
     path (CellFoundationSelfAttention) instead of BertSelfFlashAttention.
     This is required because: (a) flash-attn isn't available on Apple
     Silicon, (b) the flash path raises on output_attentions=True and never
     materialises per-head attention probabilities.
  2. Monkey-patches CellFoundationSelfAttention.forward to compute attention
     PER-HEAD in a loop instead of batched over all heads simultaneously.
     Why: AIDO.Cell-100M has seq_len=19266 (19264 fixed gene slots + 2 depth
     tokens). A batched (1,20,19266,19266) attention tensor is ~14.8 GB at
     fp16; sequential per-head caps transient memory at ~1.5 GB, which fits
     on a 32-GB Apple Silicon host with room for model weights + Python.
  3. During the patched forward, each head's attention matrix is sliced to
     (n_hvg, n_hvg) and accumulated into a global buffer keyed by layer id.
     The pipeline's "cell-averaged per-head attention tensor" is obtained
     by calling reset_buffer() / finalize_buffer() around a batch of
     forward passes.
  4. Exposes head_mask: the per-head multiplication path is preserved so
     Phase 4 (causal ablation) can zero out specific heads at eval time.

Usage:
    from aido_adapter import (
        load_aido_cell, set_capture, reset_buffer, finalize_buffer,
        run_forward_collect,
    )

    model, config = load_aido_cell("/path/to/AIDO.Cell-100M-HF",
                                   dtype=torch.float32, device="cpu")
    set_capture(hvg_indices=np.asarray([...]), enabled=True)
    reset_buffer()
    for cell_tensor, attn_mask in cell_batches:
        model(input_ids=cell_tensor, attention_mask=attn_mask)
    attn_avg = finalize_buffer()   # (n_layers, n_heads, n_hvg, n_hvg)
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

# Import the target module once; all patching happens on its globals.
from aido_cell.models import modeling_cellfoundation as _mcf

# ---------------------------------------------------------------------------
# Global capture state (shared across patched forward calls)
# ---------------------------------------------------------------------------

_STATE = {
    "enabled": False,
    "hvg_indices": None,       # LongTensor of shape (n_hvg,)
    "sum_buf": None,           # (n_layers, n_heads, n_hvg, n_hvg) fp32 on CPU
    "count": 0,                # number of cells accumulated
    "n_layers": None,
    "n_heads": None,
    # Phase 0b — value-weighted context vectors:
    "vw_enabled": False,
    "vw_sum_buf": None,        # (n_layers, n_heads, n_hvg, head_dim) fp32
    "head_dim": None,
}


def set_capture(hvg_indices: np.ndarray | torch.Tensor,
                n_layers: int, n_heads: int,
                enabled: bool = True) -> None:
    """Configure attention-capture state before a forward loop."""
    if isinstance(hvg_indices, np.ndarray):
        hvg = torch.from_numpy(np.asarray(hvg_indices, dtype=np.int64))
    else:
        hvg = hvg_indices.long()
    _STATE["hvg_indices"] = hvg
    _STATE["enabled"] = bool(enabled)
    _STATE["n_layers"] = int(n_layers)
    _STATE["n_heads"] = int(n_heads)
    reset_buffer()


def reset_buffer() -> None:
    n_hvg = len(_STATE["hvg_indices"]) if _STATE["hvg_indices"] is not None else 0
    if n_hvg == 0 or _STATE["n_layers"] is None:
        _STATE["sum_buf"] = None
        _STATE["vw_sum_buf"] = None
        _STATE["count"] = 0
        return
    _STATE["sum_buf"] = torch.zeros(
        (_STATE["n_layers"], _STATE["n_heads"], n_hvg, n_hvg),
        dtype=torch.float32, device="cpu",
    )
    if _STATE["vw_enabled"] and _STATE["head_dim"] is not None:
        _STATE["vw_sum_buf"] = torch.zeros(
            (_STATE["n_layers"], _STATE["n_heads"], n_hvg, _STATE["head_dim"]),
            dtype=torch.float32, device="cpu",
        )
    else:
        _STATE["vw_sum_buf"] = None
    _STATE["count"] = 0


def set_vw_capture(enabled: bool, head_dim: int | None = None) -> None:
    """Enable/disable value-weighted context-vector capture (Phase 0b)."""
    _STATE["vw_enabled"] = bool(enabled)
    if head_dim is not None:
        _STATE["head_dim"] = int(head_dim)


def finalize_vw_buffer() -> torch.Tensor:
    if _STATE["vw_sum_buf"] is None or _STATE["count"] == 0:
        raise RuntimeError("finalize_vw_buffer called with no captured cells or vw disabled")
    mean = _STATE["vw_sum_buf"] / _STATE["count"]
    out = mean.clone()
    return out


def finalize_buffer() -> torch.Tensor:
    """Return the cell-averaged attention tensor.

    Does NOT clear the count — call `reset_buffer()` explicitly if you want
    to start a new accumulation. This lets `finalize_vw_buffer()` read the
    same count safely after `finalize_buffer()` has been called.
    """
    if _STATE["sum_buf"] is None or _STATE["count"] == 0:
        raise RuntimeError("finalize_buffer called with no captured cells")
    mean = _STATE["sum_buf"] / _STATE["count"]
    return mean.clone()


def mark_cell_done() -> None:
    """Increment the per-cell counter (call once per forward pass)."""
    _STATE["count"] += 1


# ---------------------------------------------------------------------------
# Patched attention forward: per-head loop with HVG slicing
# ---------------------------------------------------------------------------

_Q_CHUNK = 1024  # rows-of-attention per chunk; tune for memory vs speed


def _patched_self_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    head_mask: Optional[torch.Tensor] = None,
    encoder_hidden_states: Optional[torch.Tensor] = None,
    encoder_attention_mask: Optional[torch.Tensor] = None,
    past_key_value=None,
    output_attentions: Optional[bool] = False,
    rotary_pos_emb=None,
) -> Tuple[torch.Tensor, ...]:
    """Q-chunked softmax attention with HVG capture.

    Attention is computed in chunks of ``_Q_CHUNK`` query rows at a time.
    Peak transient per chunk at fp16 with H=20, S=19266, chunk=2048 is
    ~1.6 GB for the (B,H,chunk,S) probs tensor; scores is overwritten by
    softmax, so peak over the chunk is ~3.2 GB. At 18 layers this fits
    comfortably on a 32-GB unified-memory Apple Silicon host with the
    ~400 MB fp16 model weights and python overhead. Head_mask is applied
    per-chunk.
    """
    if encoder_hidden_states is not None or past_key_value is not None:
        raise NotImplementedError("Encoder/past-kv paths are not used by AIDO.Cell")
    if rotary_pos_emb is not None:
        raise NotImplementedError("rotary_pos_emb not expected for AIDO.Cell-100M (config uses absolute)")

    B, S, _ = hidden_states.shape
    H = self.num_attention_heads
    D = self.attention_head_size
    scale = 1.0 / math.sqrt(D)

    Q = self.query(hidden_states).view(B, S, H, D).permute(0, 2, 1, 3)   # (B, H, S, D)
    K_ = self.key(hidden_states).view(B, S, H, D).permute(0, 2, 1, 3)
    V = self.value(hidden_states).view(B, S, H, D).permute(0, 2, 1, 3)
    K_t = K_.transpose(-1, -2)                                           # (B, H, D, S)
    del K_

    # Pre-allocate the output context tensor
    context = torch.empty((B, H, S, D), dtype=Q.dtype, device=Q.device)

    # attention_mask from CellFoundationModel.forward is (B, 1, S, S) fp32
    # where masked positions hold torch.finfo(torch.float).min and valid
    # positions hold 0. The encoder passes the same tensor to every layer,
    # but `.to(Q.dtype)` cast allocates a new fp16 tensor each call — in
    # 18 layers × 742 MB that accumulates fast. So:
    #  (a) reuse an already-casted mask if present as a module-level cache,
    #  (b) drop `mask_add` / `no_prob_mask` explicitly at the end to help
    #      the MPS allocator.
    if attention_mask is not None:
        if attention_mask.dtype == Q.dtype:
            mask_add = attention_mask
        else:
            mask_add = attention_mask.to(Q.dtype)                         # (B, 1, S, S)
        no_prob_mask = (attention_mask < -1e-5)                           # (B, 1, S, S) bool
    else:
        mask_add = None
        no_prob_mask = None

    capture_on = bool(_STATE["enabled"]) and (_STATE["sum_buf"] is not None) \
        and hasattr(self, "_layer_idx")
    if capture_on:
        hvg_idx = _STATE["hvg_indices"]
        layer_idx = self._layer_idx
        hvg_idx_dev = hvg_idx.to(Q.device)
        hvg_idx_np = hvg_idx.numpy()
        n_hvg = len(hvg_idx_np)

    for start in range(0, S, _Q_CHUNK):
        end = min(start + _Q_CHUNK, S)
        q_chunk = Q[:, :, start:end]                                      # (B, H, chunk, D)
        scores_chunk = torch.matmul(q_chunk, K_t) * scale                 # (B, H, chunk, S)
        if mask_add is not None:
            mask_chunk = mask_add[:, :, start:end, :]                     # (B, 1, chunk, S)
            scores_chunk = scores_chunk + mask_chunk
        probs_chunk = torch.softmax(scores_chunk, dim=-1)
        del scores_chunk
        if no_prob_mask is not None:
            no_prob_chunk = no_prob_mask[:, :, start:end, :]              # (B, 1, chunk, S)
            probs_chunk = probs_chunk.masked_fill(no_prob_chunk, 0.0)

        # ---- HVG capture for any HVG rows that fall within [start, end) ----
        if capture_on:
            hvg_rows_mask = (hvg_idx_np >= start) & (hvg_idx_np < end)
            if hvg_rows_mask.any():
                local_row_positions = torch.from_numpy(
                    (hvg_idx_np[hvg_rows_mask] - start).astype(np.int64)
                ).to(probs_chunk.device)
                # (B, H, local_rows, S)
                rows = probs_chunk.index_select(2, local_row_positions)
                # (B, H, local_rows, n_hvg)
                sub = rows.index_select(3, hvg_idx_dev)
                sub_cpu = sub.detach().to(torch.float32).cpu()            # (B, H, local_rows, n_hvg)
                # Write back to the global buffer slots
                global_row_idx = np.where(hvg_rows_mask)[0]               # indices into 0..n_hvg-1
                for b in range(B):
                    _STATE["sum_buf"][layer_idx, :, global_row_idx, :] += sub_cpu[b]
                del rows, sub, sub_cpu

        if head_mask is not None:
            probs_chunk = probs_chunk * head_mask.view(1, H, 1, 1)

        ctx_chunk = torch.matmul(probs_chunk, V)                          # (B, H, chunk, D)
        context[:, :, start:end] = ctx_chunk
        del probs_chunk, ctx_chunk

    # Drop persistent per-layer tensors before returning — without this,
    # pytorch's MPS allocator holds ~2 GB of mask + q/k/v per layer and
    # accumulates > 30 GB of reserved-but-unused buffers over 18 layers.
    del Q, K_t, V, mask_add, no_prob_mask

    # ---- VW (Phase 0b) capture: slice the context tensor (B, H, S, D) at
    # HVG rows, move to CPU, accumulate per-head mean context. ----
    if capture_on and _STATE.get("vw_enabled") and _STATE.get("vw_sum_buf") is not None:
        with torch.no_grad():
            hvg_idx_dev = _STATE["hvg_indices"].to(context.device)
            sub = context.index_select(2, hvg_idx_dev)              # (B, H, n_hvg, D)
            sub_cpu = sub.detach().to(torch.float32).cpu()
            _STATE["vw_sum_buf"][self._layer_idx] += sub_cpu.sum(dim=0)
            del sub, sub_cpu

    # (B, H, S, D) → (B, S, H*D)
    context = context.permute(0, 2, 1, 3).contiguous().view(B, S, H * D)
    if context.is_mps:
        torch.mps.empty_cache()
    return (context,)


# ---------------------------------------------------------------------------
# Patched CellFoundationAttention.__init__: swap flash → standard path
# ---------------------------------------------------------------------------

def _patched_cellfoundation_attention_init(self, config):
    nn.Module.__init__(self)
    self.ln = config.norm_cls(config.hidden_size, eps=config.layer_norm_eps)

    pos_type = config.position_embedding_type
    if pos_type != "absolute":
        raise NotImplementedError(f"Only absolute position embeddings supported, got {pos_type}")

    # Force flag OFF on the instance's config (shared object with the model)
    config._use_flash_attention_2 = False

    self.self = _mcf.CellFoundationSelfAttention(
        config, position_embedding_type=pos_type
    )
    self.output = _mcf.CellFoundationSelfOutput(config)
    self.pruned_heads = set()


# ---------------------------------------------------------------------------
# Apply patches (idempotent)
# ---------------------------------------------------------------------------

_PATCHED = False


def apply_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _mcf.CellFoundationAttention.__init__ = _patched_cellfoundation_attention_init
    _mcf.CellFoundationSelfAttention.forward = _patched_self_attention_forward
    _PATCHED = True


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_aido_cell(local_path: str, dtype: torch.dtype = torch.float32,
                   device: str = "cpu"):
    """Load AIDO.Cell-100M from a local HF snapshot.

    Returns (model, config). The model is in eval mode and moved to ``device``.
    Layer indices are annotated on each self-attention module via
    ``layer.attention.self._layer_idx = i`` so the capture buffer can key
    per-layer.
    """
    apply_patches()

    from aido_cell.models import CellFoundationConfig
    from aido_cell.models.modeling_cellfoundation import CellFoundationForMaskedLM

    config = CellFoundationConfig.from_pretrained(local_path)
    config._use_flash_attention_2 = False
    config.output_attentions = False
    config.output_hidden_states = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CellFoundationForMaskedLM.from_pretrained(local_path, config=config)
    model = model.to(dtype=dtype, device=device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    # Annotate each CellFoundationSelfAttention with its encoder layer index.
    encoder = model.bert.encoder
    for i, layer in enumerate(encoder.layer):
        layer.attention.self._layer_idx = i

    return model, config


# ---------------------------------------------------------------------------
# Preprocessing + forward convenience
# ---------------------------------------------------------------------------

def preprocess_counts_cpu(counts_row: np.ndarray) -> torch.Tensor:
    """Replicate aido_cell.utils.preprocessing.preprocess_counts for a single
    row on CPU in fp32 (avoiding the bfloat16 branch which is CUDA-only)."""
    X = torch.from_numpy(counts_row.astype(np.float32)).unsqueeze(0)   # (1, n_genes)
    total = X.sum(dim=1, keepdim=True)
    depth = torch.maximum(torch.log10(total), torch.tensor(5.0))       # (1, 1)
    Xn = torch.log1p(X / total * 10000.0)
    out = torch.cat([Xn, depth, depth], dim=1)                         # (1, n_genes+2)
    out = torch.clamp(out, max=20.0)
    return out


def run_forward_collect(model, aligned_counts: np.ndarray,
                         attention_mask_np: np.ndarray,
                         device: str = "cpu",
                         dtype: torch.dtype = torch.float32,
                         progress: bool = True) -> None:
    """Run forward passes over N cells, updating the capture buffer.

    Args:
        model: CellFoundationForMaskedLM from load_aido_cell
        aligned_counts: (N, 19264) raw counts, already aligned to AIDO.Cell gene order
        attention_mask_np: (19264,) 0/1 mask over the gene slots
        device: torch device
        dtype: input dtype (must match model dtype)
    """
    N, G = aligned_counts.shape
    assert G == 19264, f"Expected 19264-gene aligned matrix, got {G}"

    # Build the 19266-long attention mask (two trailing depth tokens are always on)
    base_mask = torch.from_numpy(
        np.concatenate([attention_mask_np, np.ones(2, dtype=np.float32)])
    ).unsqueeze(0).to(device=device, dtype=dtype)  # (1, 19266)

    import time as _t
    t_start = _t.time()
    with torch.inference_mode():
        for i in range(N):
            inp = preprocess_counts_cpu(aligned_counts[i]).to(device=device, dtype=dtype)
            _ = model.bert(input_ids=inp, attention_mask=base_mask,
                           output_attentions=False, output_hidden_states=False,
                           return_dict=True)
            mark_cell_done()
            if device.startswith("mps"):
                torch.mps.empty_cache()
            if progress:
                elapsed = _t.time() - t_start
                rate = (i + 1) / elapsed
                eta = (N - i - 1) / max(rate, 1e-9)
                print(f"[adapter] cell {i+1}/{N}  "
                      f"elapsed={elapsed:.0f}s  rate={rate:.3f}cell/s  "
                      f"eta={eta:.0f}s", flush=True)


if __name__ == "__main__":
    # Tiny smoke test: load the model, run one forward pass on a dummy input.
    # Usage: python aido_adapter.py [checkpoint_path] [device] [dtype]
    #   device: cpu|mps, dtype: float32|float16
    import sys
    local_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/Volumes/Crucial X6/MacBook/Code/biomi_automation/projects/aido-cell-100m/checkpoints/AIDO.Cell-100M-HF"
    device = sys.argv[2] if len(sys.argv) > 2 else "mps"
    dtype_name = sys.argv[3] if len(sys.argv) > 3 else "float16"
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[dtype_name]
    print(f"smoke test: device={device} dtype={dtype_name}")
    import time
    t0 = time.time()
    model, config = load_aido_cell(local_path, dtype=dtype, device=device)
    print(f"loaded in {time.time()-t0:.1f}s")
    print("config:", f"hidden={config.hidden_size}", f"layers={config.num_hidden_layers}",
          f"heads={config.num_attention_heads}", f"max_pos={config.max_position_embeddings}")
    # dummy forward with plausible expression values
    rng = np.random.default_rng(0)
    dummy_counts = rng.poisson(3.0, size=(1, 19264)).astype(np.float32)
    dummy_counts[0, 1000:] = 0.0  # most slots empty like real data
    dummy_mask = (dummy_counts[0] > 0).astype(np.float32)
    set_capture(np.arange(50, dtype=np.int64),
                n_layers=config.num_hidden_layers,
                n_heads=config.num_attention_heads, enabled=True)
    t1 = time.time()
    run_forward_collect(model, dummy_counts, dummy_mask, device=device, dtype=dtype,
                        progress=False)
    print(f"forward pass: {time.time()-t1:.2f}s")
    attn = finalize_buffer()
    print("attn shape:", tuple(attn.shape),
          "min/max:", float(attn.min()), float(attn.max()),
          "row-sum per layer0 head0 mean:",
          float(attn[0, 0].sum(-1).mean()))
    print("SMOKE TEST OK")
