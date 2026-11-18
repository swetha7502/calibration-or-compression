# Figure captions (draft, for the paper)

**Figure 1** (`figure1_ranges.pdf`; appendix version with correct↔incorrect flips: `figure1_ranges_correctness_appendix.pdf`).
Compression versus evaluation-choice noise, by benchmark. Flips = AllFlips (any change of the predicted option), token-mean scoring.
- **Bars:** the same-model noise range from median to maximum, dark for prompt templates (5 templates) and light for few-shot exemplar sets (5 draws). Each model has 20 same-model draw pairs (10 base, 10 quantized). The bar spans the median of the three methods' noise medians to the largest of their maxima.
- **Black tick:** the registered hardware (numeric) floor, the AllFlips 95th percentile over batch-size (and, for Llama, attention) configurations.
- **Markers:** the compression flip median over the 5 draws, base vs. quantized on the same draw: GPTQ (●), AWQ (■), NF4 (▲).

Exploratory (Amendments 4–5).

**Figure 2** (`figure2_forest.pdf`).
Change in accuracy from compression (quantized − base, percentage points), averaged over all 10 draws (5 templates, 5 few-shot sets), with 95% paired item-bootstrap CIs (B = 10,000).
- **Diamond:** the pooled estimate per model, the mean over 15 cells.
- **Shaded band:** ± the base model's mean absolute accuracy change between two of its own draws, i.e. the typical size of a template or exemplar switch (Qwen ±1.73 pp, Llama ±1.28 pp).

Exploratory.
