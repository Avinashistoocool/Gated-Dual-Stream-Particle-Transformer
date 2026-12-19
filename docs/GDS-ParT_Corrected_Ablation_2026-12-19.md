# Corrected GDS-ParT embedding and gate ablations on JetClass

**Technical-report draft, 19 December 2026. Validation only; not a held-out
test result or a comparison with published ParT.** One seed-37 wide run was
still running at the observation below. Complete four-arm contrasts and
conclusions must replace this provisional analysis before release.

## Abstract

We study two independently varied choices in Gated Dual-Stream Particle
Transformer (GDS-ParT): a legacy particle embedding or an opt-in
128-to-512-to-128 embedding, and shared identity-initialized relational
query/key gates or no gates. All four models retain additive pairwise
attention bias. We train each configuration from scratch with seeds 11, 23,
and 37 on the same frozen ten-million-jet JetClass training cache and assess
the same one-million-jet validation cache. Training uses an exact successful
optimizer-update contract, with 195,320 AdamW updates over ten epochs and
same-batch retries for AMP overflows. At the current snapshot, eleven of twelve
GDS runs have completed; all reported cells passed checkpoint and PBS
audits. Three arms have complete three-seed results; the wide bias-only
seed-37 result is missing, so the prespecified four-arm paired contrasts
are withheld. This is an internal architecture ablation, not evidence that
GDS-ParT outperforms official ParT: a separate scratch-trained
official-architecture arm has a demonstrated normalization and batching
confound and is excluded from the primary analysis. No held-out test set was
opened for this report.

## 1. Research question and scope

ParT supplies additive pairwise kinematic biases to particle attention
[1]. GDS-ParT can additionally summarize the relation stream for each
particle, apply shared, identity-initialized gates to the query and key
channels, and still retain the additive bias. This study asks whether the
gate and embedding-width choices improve **validation** classification in
this implementation and training protocol. "Bias only" here is a GDS-ParT
ablation, **not** the official ParT architecture. Any association between
gate choice and accuracy also reflects its additional trainable parameters;
this is not a parameter-matched causal isolation.

The four configurations form a 2-by-2 design:

| Arm | Particle embedding | Shared query/key gates | Additive pair bias | Parameters |
|---|---|---|---|---:|
| L-G | LayerNorm, 17 -> 128 -> 128 | Yes | Yes | 2,074,420 |
| L-B | LayerNorm, 17 -> 128 -> 128 | No | Yes | 2,024,756 |
| W-G | LayerNorm, 17 -> 128 -> 512 -> 128 | Yes | Yes | 2,189,620 |
| W-B | LayerNorm, 17 -> 128 -> 512 -> 128 | No | Yes | 2,139,956 |

Both embeddings use GELU and dropout; the wide embedding matches the
*widths*, not the input BatchNorm, intermediate LayerNorm, or other
operations of official ParT. The shared gate is an unconditioned,
relation-neighbor-aggregating gate reused across particle blocks
(`per_layer_gate=0`); it is not the code default's per-layer,
state-conditioned gate. All four models otherwise use eight particle
attention blocks, two class-attention blocks, 128-dimensional particle
states, eight heads, and 64-dimensional relation states.

For the gated arms, the shared relation summary and the per-head attention
logits have the form

$$
r_i=\frac{\sum_j m_j R_{ij}}{\max(1,\sum_j m_j)},\qquad
g_i^{Q,K}=1+\tanh(f_{Q,K}(r_i)),\qquad
s_{ij}^{(h)}=
\frac{(q_i^{(h)}\odot g_i^{Q,(h)})^\top
      (k_j^{(h)}\odot g_j^{K,(h)})}{\sqrt{d_h}}
+b^{(h)}(R_{ij}).
$$

Here `m` masks padded neighbors, `R` is the learned representation of
four pairwise kinematic features, and `b` is the retained additive
pairwise bias. The bias-only arms omit the gate factors, not the
relation embedding or additive bias. This is the shared-gate version
of GDS-ParT, not the optional state-conditioned per-block gate.

## 2. Data and fixed training protocol

The frozen JetClass split comprises 10,000,000 training jets and 1,000,000
validation jets, balanced across ten classes (QCD, Hbb, Hcc, Hgg, H4q,
Hqql, Zqq, Wqq, Tbqq, Tbl); the held-out test split is separate.
Seventeen constituent features and four-vectors are stored as ragged
float16 and float32 arrays respectively, truncated to at most 128
particles. Within a batch, masked arrays are zero-padded to the longest
jet. Four pairwise kinematic features are constructed at runtime. The
training loader shuffles pools of 65,536 jets and sorts each pool by
constituent count for batching; validation uses contiguous batches.
The source and train/validation cache were checked against the originally
frozen file manifests rather than regenerated from the test split. The
frozen source-manifest SHA-256 is
`2bb3498d97be8a673c4ed3ee7e6db6511a4a1cd823e542d67405594d1ead2e48`.

Each arm and seed has a fresh, separate checkpoint directory. No checkpoint
from the earlier exploratory study was resumed. All four use ten epochs,
batch size 512, AdamW with initial learning rate 0.001 and weight decay
0.01, 5% warmup followed by decay, gradient clipping at norm 1,
cross-entropy label smoothing 0.1, EMA decay 0.9999, AMP, and at most
2,000,000 pair elements per training microbatch. The update contract
retries the **same batch** after a non-finite AMP gradient and advances
the scheduler, global step, and EMA only after a successful AdamW update.
The model, optimizer, scheduler, scaler, Python/NumPy/Torch/CUDA RNG and
loader RNG are checkpointed for an exact-state resume. Each complete
ten-epoch run must have 19,532 successful updates per epoch, 195,320
overall, with matching optimizer, scheduler, global, and EMA counters.
The full-cache GPU pilot passed before the matrix was started. PBS records
and job logs identify one NVIDIA A100-PCIE-40GB GPU, four CPU cores,
64 GB host memory, PyTorch 2.5.1+cu121, CUDA 12.1, Python 3.11.18,
and NVIDIA driver 590.48.01 for the corrected HPC runs.

The reviewed training-source revision was
`218942c0da63d059a5e425cb77fd20e1937d5b2f`.
The train/validation caches and source hashes remain owner-held; this
document contains no account names, private paths, raw predictions, or
held-out results.

## 3. Evaluation and estimands

For each completed run, select the **first** epoch with maximal validation
accuracy, and take macro one-vs-one multiclass AUC from that same epoch.
Do not optimize the AUC epoch independently. The prespecified repeated
seeds are 11, 23, and 37. Report all three cells per arm, sample mean,
sample standard deviation and standard error, and a descriptive
two-sided Student-t 95%
interval with two degrees of freedom only after all three cells validate.
These small-sample intervals characterize seed-to-seed variation under
this protocol; they do not establish an independent test result.

Paired seed-level contrasts are calculated on validation-accuracy fractions
and displayed in percentage points (fraction multiplied by 100):
L-G minus L-B (legacy gate), W-G minus W-B (wide gate), W-G minus
L-G (width with gates), and W-B minus L-B (width without gates). The
difference of the two gate contrasts is a width-by-gate interaction.
Give each contrast its three paired values and mean, sample SD, SE and
descriptive t interval; report same-epoch AUC descriptively as a
secondary metric. We will not rank the models by the most favorable seed
or compare one arm's best epoch to another arm's average. The audited
reporter withholds all paired contrasts if any of the twelve GDS cells
is missing or fails validation.

If a separate, financially authorized held-out evaluation becomes possible,
lock **one** checkpoint only after all twelve cells pass: select the arm
with the greatest three-seed mean selected-epoch validation accuracy
(ties: fewer parameters, then alphabetical arm name); within that arm,
choose the seed with the median selected-epoch validation accuracy
(ties: smaller seed). Use that run's already-selected first best-accuracy
checkpoint, record its hash before inference, and evaluate it once.
This tie-breaking rule was written after the first ten GDS cells were
known, before the final two completed; it is **not** a prospectively
registered rule from before the experiment. Validation-based model
selection cannot turn validation accuracy into an unbiased test estimate.

## 4. Corrected phase-one observations

Snapshot 19 December 2026, 13:38:27 UTC. Values are from each run's selected
validation epoch; `pending` means no completed final audit, **not** an
imputed score. PBS exit 0 and exact 195,320-update checkpoint consistency
were audited for the eleven completed GDS cells.

| Arm | Seed | Selected epoch | Validation accuracy | Macro OVO AUC | AMP same-batch retries |
|---|---:|---:|---:|---:|---:|
| L-G | 11 | 10 | 0.848869 | 0.9857376 | 81 |
| L-G | 23 | 10 | 0.848811 | 0.9856757 | 81 |
| L-G | 37 | 9 | 0.848103 | 0.9856397 | 89 |
| L-B | 11 | 10 | 0.848877 | 0.9857855 | 77 |
| L-B | 23 | 10 | 0.849879 | 0.9858615 | 78 |
| L-B | 37 | 10 | 0.849376 | 0.9857943 | 78 |
| W-G | 11 | 10 | 0.851087 | 0.9860530 | 87 |
| W-G | 23 | 10 | 0.851004 | 0.9860325 | 81 |
| W-G | 37 | 10 | 0.850600 | 0.9859908 | 84 |
| W-B | 11 | 10 | 0.850180 | 0.9859788 | 82 |
| W-B | 23 | 10 | 0.850860 | 0.9860101 | 81 |
| W-B | 37 | pending | pending | pending | pending |

Three arms now have complete descriptive three-seed summaries. Intervals
use a two-sided Student-t critical value with two degrees of freedom;
they are **not** evidence of held-out generalization.

| Arm | Mean validation accuracy | Sample SD | SE | Descriptive 95% t interval | Mean same-epoch AUC |
|---|---:|---:|---:|---|---:|
| L-G | 0.848594 | 0.000426 | 0.000246 | [0.847535, 0.849654] | 0.985684 |
| L-B | 0.849377 | 0.000501 | 0.000289 | [0.848133, 0.850622] | 0.985814 |
| W-G | 0.850897 | 0.000261 | 0.000150 | [0.850250, 0.851544] | 0.986025 |
| W-B | pending | pending | pending | pending | pending |

The observed seed-11 and seed-23 wide-gate accuracy differences are
0.000907 and 0.000144 respectively. They are not a complete three-seed
effect or a significance claim. The three legacy gate differences
(-0.000008, -0.001068, -0.001273) do not support a uniform positive gate
benefit. The uncompleted W-B seed-37 cell prevents every prespecified
four-arm paired contrast, including the gate-by-width interaction; none
is imputed or selectively estimated here.

## 5. Excluded official-architecture pilot

A separately trained model instantiates the pinned Weaver official
ParticleTransformer architecture, but it does not reproduce the released
model's training recipe: the upstream JetClass script uses 50 epochs and
Ranger, whereas this matched experiment uses ten epochs and AdamW,
label smoothing and EMA. Its unexpectedly low scratch-run validation
accuracy must not be interpreted as an architecture deficit. The cached
loader zero-pads features and four-vectors; official JetClass preprocessing
wrap-pads these inputs and zero-pads only the mask. Critically, Weaver
applies BatchNorm to constituent features and pair features **before**
attention masking. When the first 65,536 training-jet counts are
arranged according to the loader's 512-jet multiplicity-bucketing rule,
the simulated batches have 98.85% real tokens and 97.82% real token
pairs, versus 34.07% and 14.46% for the first 65,536 contiguous
validation jets. Actual shuffled training pools can differ. Train and
validation constituent-count means in these bounded samples were 35.23
and 35.29; this is evidence of a batching mismatch, not a measured
source-split multiplicity shift.

A diagnostic used only frozen validation data and local inference, with
no retraining or held-out test. The first sample uses the 199 indices
at offsets 500, 1000, ..., 99,500 within each consecutive 100,000-jet
class block; the second uses 100 indices at offsets 500, 1500, ...,
99,500 per class. Public released ParT weights (SHA-256
`61e752f80d7c237d4b18b97705df416a8518dd9e3d5a78a8bbdeebadd787fec0`)
strictly loaded in Weaver 0.4.17 and achieved accuracy 0.850754 and
macro OVO AUC 0.986439 on 1,990 balanced jets sampled deterministically
from that validation cache; the scratch-run EMA predictions on the same
jets gave 0.759296 and 0.969849. This supports the basic feature and label
mapping, but does **not** prove official full-validation performance. The
bounded diagnostic ran locally under PyTorch 2.11.0+cu128 rather than the
HPC training environment; the released inference wrapper also uses
different internal autocast settings from the scratch model. Its score
is therefore not a controlled framework/precision reproduction either.
On a different 1,000 balanced validation jets, scratch raw weights
achieved 0.745 accuracy and EMA weights 0.738. With weights frozen and
only the BatchNorm modules temporarily using batch statistics in memory,
the raw model achieved 0.446 on mixed batches and 0.805 on
multiplicity-bucketed batches (ordinary evaluation mode: 0.745).
On the sorted diagnostic batches, changing only the feature BN to batch
statistics gave 0.721, changing only the pair-embedding BNs gave 0.813,
and changing both gave 0.805, compared with the unmodified 0.745.
These **invalid-for-deployment** probes deliberately use validation-batch
statistics to localize sensitivity; they are not candidate validation
scores, do not justify adjusting running statistics using validation data,
and do not identify a uniquely correct training repair. The pilot is
excluded from all primary comparisons, intervals and superiority claims.
The released weights perform well on the same zero-padded validation
cache, so zero padding **at inference alone** is not shown to cause the
scratch-model deficit; the training-time interaction with bucketed
BatchNorm remains the leading, not uniquely proven, explanation.

## 6. Limitations and next evidence

This is a three-seed internal ablation with unequal parameter counts
and validation-based epoch selection, not a held-out benchmark
or a causal attribution to gates alone. The fixed seeds and saved RNG
state do not establish bit-for-bit reproducibility across GPU software
stacks. Ten of the eleven completed GDS cells selected epoch 10, so the
locked ten-epoch budget is not evidence that the architectures have
converged. One wide seed-37 run had not
completed at this snapshot; earlier exploratory checkpoints with
miscounted AMP updates are not pooled. The original paper's released
ParT checkpoint and published results are external references, not a
matched from-scratch control. Frozen test-source integrity and a
fresh, independently verified all-in financial gate must pass before
**at most one** selected-model test evaluation; allocation-manager
Cost units must not be presented as INR. At this snapshot the account
manager returned an expired-token error, so no additional charge-bearing
test or phase-two job was launched. If these gates remain blocked, this
document remains a validation-only technical report, not a paper with
held-out generalization evidence.

The immediate next update is to audit the remaining W-B seed-37 checkpoint,
replace its pending cell and compute all prespecified paired estimates.
Any future official-model baseline requires a separately reviewed
training/validation loader and preprocessing protocol, a full-cache
pilot, and fresh independent runs; existing scratch ParT jobs must not
be retroactively relabeled as an official benchmark. Candidate repairs
include matching upstream wrap padding and the training/evaluation
batch-composition policy, or replacing batch-dependent normalization
under an explicitly *different* architecture. Neither should be applied
to the existing checkpoints or calibrated on validation data.
An upstream-recipe reproduction would additionally need its distinct
50-epoch/Ranger training exposure rather than the matched ten-epoch
AdamW study.

## References and reproducibility

1. H. Qu et al., "Particle Transformer for Jet Tagging,"
   [arXiv:2202.03772](https://arxiv.org/abs/2202.03772);
   [upstream training recipe](https://github.com/jet-universe/particle_transformer/blob/main/train_JetClass.sh),
   [JetClass input/padding configuration](https://github.com/jet-universe/particle_transformer/blob/main/data/JetClass/JetClass_full.yaml),
   and [released weights](https://github.com/jet-universe/particle_transformer/blob/main/models/ParT_full.pt).
2. [JetClass dataset release](https://zenodo.org/records/6619768).
3. The exact-update trainer, frozen-run preflight and validation-only
   checkpoint auditor are `train_gds_part.py`,
   `hpc/run_iitd_matched.sh` and `hpc/report_exact_matrix.py` at
   the source revision above. The original GDS-ParT architecture and
   historical exploratory results are described separately in
   `GDS-ParT_Technical_Report.tex`; none are pooled with this study.
