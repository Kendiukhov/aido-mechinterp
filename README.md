# AIDO.Cell-100M — target model for pipeline runs

Second external target model for the `biomi_automation` interpretability pipelines (after `../maxtoki/`). This folder holds run artefacts, configs, and notes for applying the pipelines in `../../pipelines/` to AIDO.Cell-100M.

## Model identity

- **Name:** AIDO.Cell-100M
- **Developer:** GenBio AI (part of the AIDO — AI-Driven Digital Organism — model family)
- **Paper:** *Scaling Dense Representations for Single Cell with Transcriptome-Scale Context*, bioRxiv 2024.11.28.625303 — [link](https://www.biorxiv.org/content/10.1101/2024.11.28.625303v1)
- **HF model card:** [`genbio-ai/AIDO.Cell-100M`](https://huggingface.co/genbio-ai/AIDO.Cell-100M)
- **Code repo:** [`genbio-ai/ModelGenerator`](https://github.com/genbio-ai/ModelGenerator) — the `AIDO.Cell` family lives under `experiments/AIDO.Cell`; quickstart path `huggingface/aido.cell`
- **License:** GenBio AI Community License (custom; not OSI-approved — review terms before redistribution or derivative releases)
- **Gated:** no (public, direct download — no HF token needed)

## Architecture (confirmed from `checkpoints/AIDO.Cell-100M-HF/config.json`)

| Field | Value |
|---|---|
| `architectures` | `CellFoundationForMaskedLM` |
| `model_type` | `cellfoundation` (custom — not a stock HF class) |
| Parameters | 99.9M |
| `num_hidden_layers` | 18 |
| `hidden_size` | **640** (model card said 650 — card was rounded; actual is 640) |
| `num_attention_heads` | 20 |
| **implied `head_dim`** | **32** (640 / 20) — clean, confirms earlier ambiguity |
| `intermediate_size` | 1664 |
| `hidden_act` | `swiglu` |
| `normalization_type` | LayerNorm (`layer_norm_eps` = 1e-5) |
| `max_position_embeddings` | **19,264** (transcriptome-scale — ~19k gene slots per cell) |
| `position_embedding_type` | `absolute` with `rotary_percent: 1.0` (both flags present; runtime behaviour TBD) |
| `vocab_size` | **16** (see note below — main expression signal goes through the `bin_num=100` auto-discretisation, not the main vocab) |
| `bin_num` | 100 (expression-value discretisation bins) |
| `bin_alpha` | 1.0 |
| `type_vocab_size` | 2 |
| `tie_word_embeddings` | false |
| `mask_token_id` / `pad_token_id` | -1 / -2 (negative — custom handling, not standard HF ids) |
| `torch_dtype` | **float32** (checkpoint is fp32 on disk, despite bf16 training) |
| `_use_flash_attention_2` | true (flag set in config; actual kernel path depends on runtime) |
| `self_attn_type` | `core` |
| `transformers_version` | 4.38.0.dev0 |

**Tokenisation.** Unlike Geneformer (rank-based) and scGPT (value-bin), AIDO.Cell uses an **auto-discretisation strategy** for encoding continuous gene expression values: each of the ~19k gene slots holds a continuous expression value which the model bins into one of 100 buckets (`bin_num: 100`) before the main transformer stack. The headline `vocab_size: 16` is misleading as a "token count" — it refers only to the small set of structural tokens (pad/mask/CLS-like); the primary input signal flows through the expression-value discretisation path, **not** through a stable gene ↔ token-id mapping. This is a qualitative departure from pipelines that assume a fixed `gene ↔ token_index` table.

## Training data

- 50 million human single cells
- 100+ tissue types
- 963 billion gene tokens total
- Sources: GEO, DISCO, hECA, Single Cell Portal
- Compute: 256 × H100 GPUs, ~3 days, bfloat16

## Primary tasks (per model card)

- Zero-shot clustering
- Cell-type classification
- Perturbation modelling
- General single-cell representation learning across diverse human tissues

## What this means for our pipelines

- **Architectural shift vs. MaxToki.** MaxToki is Llama-family causal LM (autoregressive, over *cells* in a trajectory). AIDO.Cell is BERT-family bidirectional encoder (over *genes* in a single cell). Pipelines that assume causal-mask structure (e.g. trajectory-steering in `sparse-autoencoders/03-exhaustive-mapping-and-steering.md`) must be reframed; pipelines that assume single-cell "bag-of-genes" inputs (attention-GRN, spectral-geometry, topology-141, SAE mega-pipeline) map more naturally.
- **Attention extraction.** Should work via standard `transformers` `output_attentions=True` — but only if the ModelGenerator codebase exposes a vanilla HF-compatible class. If AIDO.Cell ships a custom `modeling_*.py` that requires `trust_remote_code=True`, we may need to wire up the eager-attention path manually (see the scGPT/Geneformer adapter patterns used in `repos/biomechinterp-framework/` and `repos/bio-sae/` for precedent — both handle non-vanilla attention surfaces).
- **Residual-stream hooks.** `output_hidden_states=True` should yield 19 tensors (embedding + 18 layers). Per-layer SAE training in the mega-pipeline scales linearly with depth — 18 layers is between scGPT (12) and Geneformer V2-316M (18), so the compute profile will be Geneformer-like.
- **Context length vs. gene budget.** AIDO.Cell's headline is "transcriptome-scale context" (~19k genes per cell), which is **roughly 10× the Geneformer budget** (≤2048) and a qualitative departure from the convention that pipelines like the attention-GRN battery were tuned against. Memory footprint for an `n_genes × n_genes` attention tensor at ~19k scales as ~1.5 GB per head per cell at fp32 — rollup strategies will need to be reworked or sampled.
- **Tokeniser impact.** The auto-discretisation scheme means "token → gene" mappings are per-cell (continuous-expression-dependent) rather than stable across cells. Any pipeline that assumes a fixed `gene ↔ token_index` table (most of them) will need an adapter that recovers the gene identity from positional metadata rather than the token value.

## Plan for running the pipelines against AIDO.Cell-100M

Proposed order (cheap → expensive), mirroring the MaxToki plan:

1. **Sanity / setup** (`setup/`) — download HF safetensors (this step), clone `genbio-ai/ModelGenerator` into `../../repos/ModelGenerator/` and pin a commit, verify `output_attentions` / `output_hidden_states` hook paths, resolve the head-dim ambiguity from `config.json`, identify the tokeniser + gene-symbol mapping, run a minimal forward-pass smoke test on a handful of Tabula Sapiens cells, document the actual context length and attention-surface shape.
2. **`residual-stream-spectral-geometry`** — cheapest; needs only hidden states. Validates the full hook path and produces a first look at AIDO.Cell's representational geometry.
3. **`attention-grn-extraction-and-evaluation`** — next cheapest (reuses the attention extraction path from 1). Runs the 153-test battery.
4. **`topology-geometry-141-hypotheses`** — reuses gene-embedding extractions; adds scGPT + Geneformer V2-316M as cross-model references.
5. **`sparse-autoencoders/` mega-pipeline** — most expensive (per-layer SAE training across 18 layers).
6. **`manifold-discovery-extraction-compactification`** — run last.

Folder convention (created per run as pipelines execute):

```
projects/aido-cell-100m/
├── README.md                           ← this file
├── checkpoints/
│   └── AIDO.Cell-100M-HF/              ← HF safetensors snapshot (this step)
├── setup/                              ← download + smoke-test scripts, repo commit pin
├── runs/
│   ├── spectral-geometry/
│   ├── attention-grn/
│   ├── topology-141/
│   ├── sae/
│   └── manifold-discovery/
└── notes/                              ← observations, surprises, deviations from paper-of-origin
```

## Open questions to resolve during setup

- `CellFoundationForMaskedLM` is a **custom architecture** (`model_type: cellfoundation`), not a stock HF class. Does loading via `AutoModel.from_pretrained(..., trust_remote_code=True)` work out of the box (there are no `modeling_*.py` files in the HF snapshot)? Or must we install the `modelgenerator` Python package from `ModelGenerator` and use its native loader? Resolve before any hook-based pipeline.
- `config.json` sets both `position_embedding_type: absolute` **and** `rotary_percent: 1.0`. Which is actually used at runtime? This affects per-position attention-rollup interpretation in the attention-GRN pipeline.
- `_use_flash_attention_2: true` is set in the config. For per-head attention extraction (attention-GRN battery) we need standard eager attention — does `attn_implementation="eager"` override the flag cleanly, or does the custom `self_attn_type: "core"` path ignore it? This is a direct analogue of pitfall #3 in `../../pipelines/attention-grn-extraction-and-evaluation.md`.
- How does the **auto-discretisation** map raw expression values to 100 bins — is the mapping stored in a separate artefact, baked into model weights, or computed per-cell on the fly? Does it expect log-normalised counts, raw counts, or z-scored values?
- What is the **gene-symbol ordering** for the 19,264 input slots? Where does that list live in `ModelGenerator` — a static file in the repo, or derived from a tokeniser artefact? `max_position_embeddings: 19264` looks like a specific gene panel, not a generic upper bound.
- The 99.9M parameter count vs. `vocab_size: 16` × `hidden_size: 640` → trivially small embedding table (10,240 params). Confirmed: the parameter budget is concentrated in the 18 transformer layers (~95M params at these dimensions) + the expression-bin embedding table (100 × 640 ≈ 64k) + output heads. Useful sanity check to do post-download.
- Both `model.safetensors` (399 MB) and `pytorch_model.bin` (399 MB) are present in the snapshot (total ~763 MB on disk). For pipeline work we will only use the safetensors copy — `pytorch_model.bin` is retained for now but can be deleted if disk pressure becomes an issue (the external drive is at 92% capacity).

## Source references

- Paper PDF: not yet added to `../../references/`. To add: download from bioRxiv 2024.11.28.625303 and save as `references/2024.11.28.625303_Sun_AIDO_Cell.pdf` (confirm first-author name from the paper).
- Code: [`genbio-ai/ModelGenerator`](https://github.com/genbio-ai/ModelGenerator) — not yet cloned. To clone into `../../repos/ModelGenerator/` and pin.
- Model family (larger variants also on HF): `genbio-ai/AIDO.Cell-3M`, `AIDO.Cell-10M`, `AIDO.Cell-100M` (this one), `AIDO.Cell-650M`, `AIDO.Cell-3B`.
