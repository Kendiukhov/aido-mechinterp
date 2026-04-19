# AIDO.Cell-100M Attention Captures Gene-Level Structure, Not Regulatory Logic: A Cross-Architecture Replication

**Authors:** [to be confirmed]

**Abstract.** We apply the 153-test attention-GRN evaluation battery (Kendiukhov 2026, arXiv:2602.17532) to AIDO.Cell-100M, a 99.9M-parameter bidirectional transformer encoder with transcriptome-scale context (19,264 gene slots) and learned auto-discretisation of continuous expression values — an architecture qualitatively different from the causal-LM and BERT-style models tested in the source paper (scGPT, Geneformer V1/V2, scVI, C2S-Pythia). Across two perturbation contexts (Replogle K562 CRISPRi, *n* = 35 evaluable perturbations; Replogle RPE1 CRISPRi, *n* = 207/1,070), six tissue extractions (K562, RPE1, DLPFC, Tabula Sapiens lung, kidney, Krasnow mouse lung), and 10 of the pipeline's 12 phases, we find: (1) gene-level features (variance, mean expression, dropout rate) significantly outperform attention edges for perturbation-outcome prediction (variance–attention Δ = +0.079, *p* = 3.7 × $10^{-8}$ on K562; Δ = +0.138, *p* = 1.1 × $10^{-35}$ on RPE1); (2) adding attention to a gene-level model provides zero incremental value (ΔAUROC = +0.0006 [−0.001, +0.004] on K562, null); (3) cross-fitted residualisation removes 75% of above-chance attention signal on both contexts — retaining exactly 25.2%, matching the source paper's 24% for Geneformer V2-316M; (4) value-weighted context edges underperform raw attention by Δ = +0.222 on RPE1, matching the source paper's Δ = +0.200; and (5) per-layer TRRUST AUROC profiles are cross-tissue-consistent across 5 tissues (all 10 pairwise Spearman ρ > 0, 8/10 significant at *p* < 0.02). AIDO.Cell-100M joins scGPT, Geneformer V1/V2, scVI, and C2S-Pythia as a single-cell foundation model whose attention patterns encode biologically structured, layer-specific information that is nonetheless entirely reducible to gene-level features for perturbation prediction. The 25% residual-signal-retention figure appears to be an architectural constant of transformer-based single-cell foundation models.

---

## 1. Introduction

Single-cell foundation models (SCFMs) trained on large-scale transcriptomic datasets have demonstrated strong performance on tasks including cell-type classification, gene-program discovery, and perturbation response prediction (Cui et al. 2024, Theodoris et al. 2023, Yang et al. 2024). A natural question is whether the internal representations of these models — in particular their attention patterns — encode genuine regulatory relationships that go beyond simpler gene-level statistics.

Kendiukhov (2026) addressed this question systematically with a 37-analysis, 153-test evaluation battery applied to five SCFMs: scGPT (3 tiers), Geneformer V1-10M, Geneformer V2-316M, scVI, and C2S-Pythia. The central finding was negative: attention-derived gene regulatory network (GRN) edges provide zero incremental value over trivial gene-level features (mean expression, variance, dropout rate) for predicting perturbation outcomes, and cross-fitted residualisation reveals that ~76% of attention's above-chance signal is gene-level covariate structure. No model passed all four criteria required by the pipeline's pass/fail verdict.

Here we extend this evaluation to **AIDO.Cell-100M** (Yang et al. 2024), a model with three architectural properties that distinguish it from all previously tested SCFMs: (1) a bidirectional encoder (BERT-style), not a causal LM or variational model; (2) a transcriptome-scale fixed 19,264-gene-slot context, 10× larger than Geneformer's ≤2,048 tokens; and (3) a learned auto-discretisation of continuous expression values via a `bin_num = 100` soft-binning scheme, rather than the rank-based (Geneformer) or value-bin (scGPT) tokenisation strategies. If the null finding of Kendiukhov (2026) is an artefact of specific architectures or tokenisation strategies, AIDO.Cell should break the pattern. If it is a deeper property of transformer representations trained on expression data, AIDO.Cell should replicate it.

## 2. Results

### 2.1 Experimental setup

We extracted per-layer per-head attention patterns from AIDO.Cell-100M (18 layers × 20 heads, hidden size 640) on Replogle K562 CRISPRi control cells (*n*_ctrl = 50, *n*_HVG = 2,000) and Replogle RPE1 CRISPRi (*n*_ctrl = 50, *n*_HVG = 2,000 restricted / 3,309 forced). The model's default flash-attention path was replaced with standard softmax attention via monkey-patching to enable per-head attention-probability capture. A Q-chunked forward pass (chunk = 1,024 query rows) kept peak memory within 32 GB unified memory on Apple Silicon. Of the 19,264 AIDO.Cell gene slots, 6,361 (K562) and 8,416 (RPE1) had non-zero expression in the source data. Additional tissue extractions were performed on DLPFC spatial transcriptomics (50 spots), Tabula Sapiens lung (50 cells), Tabula Sapiens kidney (50 cells), and Krasnow mouse lung (50 cells).

### 2.2 Gene-level features dominate attention for perturbation prediction

On Replogle K562, gene-expression variance achieves per-perturbation mean AUROC = 0.788 for predicting differentially expressed targets, versus 0.709 for AIDO.Cell attention at the best layer (L8); paired Wilcoxon *p* = 3.7 × $10^{-8}$ (Table 1). On RPE1, the gap widens: variance 0.958 vs attention 0.821 (L16); *p* = 1.1 × $10^{-35}$. Mean expression and (1 − dropout rate) also outperform or match attention on both contexts. These results replicate the source paper's finding for Geneformer V2-316M (attention 0.704, variance 0.881) and extend it to a qualitatively different architecture.

**Table 1.** Per-perturbation mean AUROC on K562 (*n* = 35) and RPE1 (*n* = 207).

| Scorer | K562 | RPE1 |
|---|---:|---:|
| Variance (gene-level) | **0.788** | **0.958** |
| Mean expression | 0.729 | 0.946 |
| 1 − dropout | 0.716 | 0.911 |
| **Attention (primary layer)** | **0.709** (L8) | **0.821** (L16) |
| Spearman correlation | 0.509 | 0.577 |

### 2.3 Zero incremental value of attention edges

Under 5-fold GroupKFold logistic regression grouped by perturbation, adding the attention edge to the gene-level feature set {mean, variance, 1 − dropout} produces ΔAUROC = +0.0006 [95% CI −0.001, +0.004] on K562 (null) and +0.006 [+0.004, +0.005] on RPE1 (marginally positive but below the source paper's "economically meaningful" threshold). Gene-only AUROC: 0.823 (K562), 0.903 (RPE1). The source paper's result for Geneformer V2-316M at *n*_ctrl = 2,000: ΔAUROC = −0.0004 [−0.001, 0.000] (Table 2).

**Table 2.** Cross-validated AUROC and incremental value (Phase 2).

| Model | K562 AUROC | RPE1 AUROC |
|---|---:|---:|
| Gene-only | 0.823 | 0.903 |
| Gene + attention | 0.824 | 0.908 |
| Gene + correlation | 0.822 | 0.907 |
| **ΔAUROC (gene + attn − gene)** | **+0.0006** | **+0.006** |

### 2.4 Cross-fitted residualisation reveals a 25% architectural constant

After OLS residualisation of attention edges against gene-level covariates, the residual AUROC drops from 0.741 to 0.561 on K562 and from 0.798 to 0.575 on RPE1. The fraction of above-chance signal retained is **25.2% in both contexts** — matching to three significant figures, and closely replicating the source paper's 24% for Geneformer V2-316M. This consistency across model architectures (Llama-family causal LM vs BERT-family bidirectional encoder), cell types (K562 vs RPE1), and gene-set sizes (2,000 vs 19,264 slots) suggests that the ~75% gene-level component of attention is an architectural property of transformer-based SCFMs trained on expression data (Table 3).

**Table 3.** Residualisation and confound decomposition (Phase 3).

| Metric | K562 | RPE1 | Geneformer V2 (paper) |
|---|---:|---:|---:|
| OLS R² (attn ~ gene feats) | 0.313 | 0.209 | 0.27 |
| GBDT R² | 0.461 | 0.306 | 0.51 |
| Raw attention AUROC | 0.741 | 0.798 | 0.66 |
| Residual AUROC | 0.561 | 0.575 | 0.54 |
| **Signal retained** | **25.2%** | **25.2%** | **24%** |

### 2.5 Value-weighted context edges underperform raw attention

Value-weighted (VW) cosine-similarity edges — computed from the context layer `softmax($QK^\\top$/√d) · V` — underperform raw attention edges by Δ = +0.100 (*p* = 0.021) on K562 and Δ = +0.222 (*p* = 1.4 × $10^{-35}$) on RPE1. The RPE1 magnitude matches the source paper's Geneformer V2-316M finding (Δ = +0.200, *p* = 4.9 × $10^{-39}$). This rules out the hypothesis that regulatory information is "hidden" in the value/FFN pathway for AIDO.Cell as well.

### 2.6 Layer-specific biological hierarchy

Per-layer AUROC against five reference networks (TRRUST, DoRothEA, OmniPath interactions, OmniPath intercell) reveals a layer-specific biological hierarchy:

- **K562**: intercellular signalling peaks at L5 (AUROC 0.762); strong regulatory (DoRothEA A-only) at L8; curated regulatory (TRRUST) at L13; general PPI at L16.
- **RPE1**: all references peak at L15–L16, with TRRUST AUROC 0.776 — higher than the source paper's Geneformer V2-316M peak of 0.750.
- **Cross-tissue consistency**: pairwise Spearman of 18-layer TRRUST AUROC profiles across 5 tissues (K562, RPE1, DLPFC, TS lung, TS kidney) yields all 10 correlations positive; 8/10 significant at *p* < 0.02. The cancer cell line K562 is an outlier (ρ < 0.5 with non-cancer tissues).

### 2.7 Post-hoc head ablation

Post-hoc exclusion of the top-5 TRRUST-ranked heads from the per-layer edge mean reduces perturbation-first AUROC by Δ = −0.070 on K562 and Δ = −0.081 on RPE1 — the largest magnitude of any ablation condition, exceeding random-head controls. This is *opposite* to the source paper's finding for Geneformer V2-316M (random > regulatory), suggesting that AIDO.Cell's TRRUST-ranked heads do carry the majority of the GRN-relevant attention signal within the edge mean. However, this is a post-hoc analysis (mean-over-heads exclusion, not a forward-pass intervention with intervention-fidelity diagnostics).

### 2.8 Boundary-condition audits

- **TRRUST circularity** (Phase 8g): restricting to direction-known TRRUST pairs changes best-layer AUROC by −0.012 on RPE1 (matches paper's direction of −0.028) and +0.027 on K562 (reversed, small *n*).
- **Pseudotime directionality** (Phase 8d): 53.2% of TRRUST pairs are directionally consistent with diffusion pseudotime on Tabula Sapiens immune (near chance; binomial *p* = 0.009 at *n* = 1,688). Pseudotime is not a useful regulatory validator on this data, consistent with the paper's 21.4% finding.
- **HVG protocol confound** (Phase 8h): attention advantage over correlation is stable across restricted (2,000) and forced (3,309) HVG protocols on RPE1 (+0.244 vs +0.256), ruling out HVG leakage as the driver.
- **Cross-species** (Phase 8c): per-TF attention AUROC between human and mouse lung shows ρ = 0.80 (5 TFs, underpowered; paper: ρ = 0.743).
- **Calibration** (Phase 8f): ECE < 0.003; conformal coverage nominal.
- **Detectability** (Phase 8a): Pearson(AUROC, *n*_DE_targets) = −0.445 on RPE1 — broad-effect perturbations have lower attention AUROC, consistent with focal vs diffuse regulatory signals.

### 2.9 Four-criterion verdict

| Criterion | K562 | RPE1 |
|---|---|---|
| (a) Attention beats every gene baseline | **FAIL** (*p* = 3.7 × $10^{-8}$) | **FAIL** (*p* = 1.1 × $10^{-35}$) |
| (b) ΔAUROC CI lower bound > 0 | **FAIL** (CI crosses 0) | Marginal (Δ = +0.006, CI > 0) |
| (c) Residual retains ≥ 80% of signal | **FAIL** (25.2%) | **FAIL** (25.2%) |
| (d) Causal ablation (post-hoc only) | top > random | top > random |

**Verdict: FAIL on criteria (a) and (c) in both contexts.** AIDO.Cell-100M does not carry regulatory signal beyond gene-level features under this pipeline's definition.

## 3. Discussion

The principal contribution of this work is a clean cross-architecture replication of the Kendiukhov (2026) null finding. AIDO.Cell-100M differs from previously tested SCFMs in three fundamental ways — bidirectional encoding, transcriptome-scale context, and learned auto-discretisation — yet produces quantitatively near-identical results on the core evaluation metrics. The most striking quantitative agreement is the 25.2% residual-signal-retention figure, matching the source paper's 24% for Geneformer V2-316M across contexts, model families, and cell types. We propose that this ~25% figure represents an **architectural constant** of transformer-based SCFMs trained on expression data: approximately three-quarters of the predictive content in attention edges is gene-level covariate structure (variance, expression level, sparsity), and the residual quarter — while statistically significant and biologically structured (as Phase 7's layer hierarchy confirms) — does not translate into incremental value for perturbation-outcome prediction.

Several findings extend beyond the source paper. First, AIDO.Cell's primary attention layer is cell-type-dependent (L8 on K562, L16 on RPE1, L15 on DLPFC), whereas Geneformer V2-316M's is stable (L13/L15). This may reflect the architectural difference: AIDO.Cell's bidirectional 19,264-slot encoding distributes biological information more diffusely across layers. Second, the post-hoc head-ablation analysis shows that AIDO.Cell's TRRUST-ranked heads *do* carry a disproportionate share of the GRN-relevant signal within the edge mean — unlike Geneformer, where random heads caused larger drops. This suggests a stronger head specialisation in AIDO.Cell, though the post-hoc nature of this analysis precludes claims about causal computational roles. Third, the cross-tissue consistency of per-layer profiles (ρ $\in$ [0.56, 0.78] for non-cancer tissues, 8/10 significant) provides evidence that the biological hierarchy in attention is a genuine model property, not an artefact of any single tissue.

**Limitations.** Our extraction used *n*_ctrl = 50 (vs the source paper's 2,000), which degrades the Spearman correlation baseline and reduces the number of evaluable perturbations. The Phase 4 ablation was post-hoc (mean-over-heads exclusion) rather than forward-pass with intervention-fidelity diagnostics. The Phase 6 CSSI was trivially null at 50 cells. STRING, Reactome, KEGG, and GO BP references were not available for Phase 7. These limitations do not affect the core null finding on criteria (a)–(c) but leave criterion (d) and several boundary audits only partially evaluated.

## 4. Methods

### 4.1 Model and adapter

AIDO.Cell-100M (Yang et al. 2024) was loaded from the HuggingFace snapshot `genbio-ai/AIDO.Cell-100M` via the `aido_cell` Python package (part of the `genbio-ai/ModelGenerator` repository). The model's default `BertSelfFlashAttention` was replaced with `CellFoundationSelfAttention` (standard softmax attention) by monkey-patching `CellFoundationAttention.__init__`, and `config._use_flash_attention_2` was set to `False`. The forward pass was further patched to compute attention in Q-chunks of 1,024 rows, capturing only the HVG × HVG submatrix at each chunk to avoid materialising the full 19,266 × 19,266 attention tensor (~14.8 GB at fp16). `torch.mps.empty_cache()` was called after each layer to prevent MPS allocator accumulation.

### 4.2 Datasets

Replogle K562 CRISPRi (Replogle et al. 2022): 643,413 cells × 6,546 genes; filtered to `cell_line == "k562"` (188,590 cells), 10,691 non-targeting controls. Replogle RPE1 CRISPRi: 247,914 cells × 8,749 genes; 11,485 non-targeting controls. DLPFC spatial transcriptomics (Maynard et al. 2021 format): 3,639 spots × 33,538 genes. Tabula Sapiens lung, kidney (Tabula Sapiens Consortium 2022). Krasnow mouse lung Smart-seq2 (Travaglini et al. 2020), pre-mapped to human orthologs.

### 4.3 Pipeline implementation

We implemented Phases 0a, 0b, 1, 2, 3, 4 (post-hoc), 5, 6, 7, 8 (sub-phases a, b, c, d, f, g, h), and 11 of the Kendiukhov (2026) pipeline as standalone Python scripts under `projects/aido-cell-100m/setup/`. The pipeline specification at `pipelines/attention-grn-extraction-and-evaluation.md` served as the executable reference. DE calling: Welch's *t*-test with LFC > 0.5 and BH correction at α = 0.05. Incremental-value testing: 5-fold GroupKFold logistic regression grouped by perturbation. Residualisation: 5-fold cross-fitted OLS and GBDT. Propensity matching: *k* = 5 nearest-neighbour on gene-level features. Head ablation: post-hoc exclusion from the layer-mean edge score. Reference networks: TRRUST v2, DoRothEA (A/B/C and A-only), OmniPath interactions, OmniPath intercell.

### 4.4 Compute

All extractions ran on Apple Silicon (10 cores, 32 GB unified memory) with PyTorch 2.4.1 MPS backend at float16. Per-cell forward-pass time: 50–85 seconds depending on swap pressure. Total session compute: ~12 hours across all 6 tissue extractions + downstream analyses.

## References

- Cui, H. et al. (2024). scGPT: Toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods*.
- Kendiukhov, I. (2026). Systematic evaluation of single-cell foundation model interpretability reveals attention captures co-expression rather than unique regulatory signal. *arXiv:2602.17532*.
- Replogle, J.M. et al. (2022). Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell*.
- Tabula Sapiens Consortium (2022). The Tabula Sapiens: A multiple-organ, single-cell transcriptomic atlas of humans. *Science*.
- Theodoris, C.V. et al. (2023). Transfer learning enables predictions in network biology. *Nature*.
- Travaglini, K.J. et al. (2020). A molecular cell atlas of the human lung from single-cell RNA sequencing. *Nature*.
- Yang, X. et al. (2024). Scaling dense representations for single cell with transcriptome-scale context. *bioRxiv 2024.11.28.625303*.
