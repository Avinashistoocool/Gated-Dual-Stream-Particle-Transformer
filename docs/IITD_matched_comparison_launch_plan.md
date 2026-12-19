# IITD matched-comparison protocol and launch status

Prepared 18 December 2026. This is a reproducibility record, **not** a
submission instruction or a report of completed comparison results. Private
account identifiers, paths, authorization records, job IDs and output logs are
deliberately omitted.

**Status addendum (19 December 2026):** The corrected phase-one jobs were
submitted after a successful full-cache pilot. The completed GDS cells
have passed exact-update checkpoint audits, but the official-architecture
P-O scratch run is **not** an interpretable official-ParT baseline:
the multiplicity-bucketed training and contiguous validation loaders
present very different fractions of padded feature and pair inputs to
Weaver's pre-mask BatchNorm, and the cache's zero padding differs from
official JetClass wrap padding. A bounded released-weight check supports
the feature/label mapping; a frozen-weight BN-mode sensitivity check
implicates pair-feature normalization without proving a unique repair.
The [corrected GDS-only validation ablation](GDS-ParT_Corrected_Ablation_2026-12-19.md)
excludes P-O from primary contrasts and explicitly lists unfinished
cells. Phase two and P-O reruns are deferred; the held-out test is still
blind, and the allocation-manager session must be renewed and current
INR liabilities verified before any further charge-bearing evaluation.
The frozen design below records the original protocol, not an assertion
that a valid official-ParT comparison has been completed.

## Frozen design

The predeclared full comparison has five architectures and three independent
seeds (11, 23, 37), for **15 separate one-GPU jobs**. L-G and L-B retain the
legacy particle embedding; W-G and W-B select the opt-in 128 -> 512 -> 128
wide embedding. G uses shared identity-initialized gates, while B omits gates
but keeps the additive pair bias. P-O trains the official
`weaver.nn.model.ParticleTransformer` **from scratch**, not from released
reference weights. Width-matching the GDS embedding does **not** reproduce
the official ParT embedding's normalization and activation.

Every arm uses the same verified train/validation source IDs and cache:
10 million training jets, one million validation jets, max 128 particles,
10 epochs and 195,320 optimizer updates. The common recipe is batch 512,
AdamW (learning rate 0.001, weight decay 0.01), warmup fraction 0.05,
label smoothing 0.1, gradient clipping 1 and EMA 0.9999. The GDS arms
share a cap of 2,000,000 pair elements per optimizer step and use
eight attention layers, two CLS layers, pair bias and shared gates
(`--per_layer_gate 0`). Each seed/arm has a unique, initially empty
persistent run directory; neither old checkpoints nor the separate
20-epoch exploratory wide run is a valid resume source.

Use the reviewed `hpc/matched_seed{11,23,37}_{lg,lb,wg,wb,po}.pbs`
definitions with `hpc/run_iitd_matched.sh` only after staging the code,
verifying `CODE_HASHES`, `SOURCE_COMMIT`, `DATA_HASHES`, `CACHE_HASHES`
and the original `FROZEN_MANIFEST`, and setting `BASE`, `DATA`,
`RUN_ROOT` and `PYTHON` to privately verified paths. The source and cache
preflight covers **only train and validation**; it checks the corresponding
120 frozen manifest records with explicit, contained path translation.
The jobs do not pass a test path to either trainer. Before the *first*
held-out inference, independently build and attest the complete test cache
against all **135** original source/cache file hashes and preprocessing
metadata. A byte mismatch blocks test inference; never mint a replacement
manifest from the newly built cache without independent review.

The released official ParT reference weights are not a matched baseline.
`train_part_official.py` uses the hash-pinned `weaver-core==0.4.17`
dependency and tests checkpoint reload and synthetic training. A
representative IITD full-cache GPU pilot has since passed, but it does
not verify full-epoch validation behavior; the P-O baseline caveat above
applies. Likewise, the separate exploratory
wide run used seed 0, 20 epochs and a *different* microbatch cap; its
throughput or validation metrics do not establish matched-arm outcomes.
The architectures differ in capacity. Compare locked held-out metrics on
identical data and budgets, not the apparent sharpness of PCA plots.

**Recovery note (19 December 2026):** The original staged 15-job
revision is not an exact optimizer-update comparison: GDS AMP overflows
were counted as scheduled steps even when AdamW skipped an update.
Several seed-11 jobs also failed after a simultaneous filesystem-related
incident; the official ParT jobs failed before a completed epoch.
Keep existing checkpoints as exploratory evidence, **not** as inputs to a
corrected matched run. The updated runner opts GDS into
`--exact_updates`, retries overflow on the same batch, and checks the
AdamW step count before saving; the official trainer uses the same
counted-update rule and keeps the official pair embedding in float32
under AMP to avoid nonfinite pair-embedding gradients while retaining
the official architecture and checkpoint tensor names. This is a
numerical-precision deviation from the unmodified Weaver forward,
not a claim of identical computations. Fresh corrected runs need newly staged and hashed
code, separate empty run directories, a bounded real-data GPU pilot,
independently verified data, and a fresh spending gate. The earlier
authorization discrepancy was reconciled in allocation-manager Cost
units on 19 December, but a Cost-unit-to-INR billing statement has not
been independently verified. This recovery note describes the
pre-submission state; the fresh corrected phase-one launch followed the
pilot, as recorded in the status addendum.

The corrected revision also writes GDS exact-update checkpoints through a
same-directory pending file and atomic rename. A leftover pending file blocks
automatic resume rather than silently accepting an ambiguous checkpoint.
Before the corrected phase-one launch, the isolated
`hpc/pilot_iitd_exact.pbs` ran on one PADUM A100 40GB with a new
`matched_all15_*` RUN_ROOT. The pilot
uses a separate `pilot_wg_s11` directory, leaving all 15 production run
names unoccupied. The pilot
reuses the matched jobs' code/source/cache/manifest and package preflight,
then samples two **real cached training batches** per GDS architecture at
seed 11 and official ParT at seeds 11, 23 and 37. It checks actual AdamW,
scheduler and EMA update counts, float32 official pair embedding, finite
losses, and a checkpoint round-trip of optimizer, scaler, Python/NumPy/Torch/
CUDA and loader RNG state. This is a bounded initial numerical and I/O
smoke test, **not** a full epoch, a validation score, an end-to-end resume
demonstration, or proof that all later steps remain stable. Inspect its
`pilot_results.json` and PBS exit/log before scheduling any full runs.

The pilot requests Standard, one GPU, four CPUs, 64 GB and at most **two
hours** (published nominal resource bound ₹2.80, optional 18% planning
margin ₹3.304). It runs only in PBS, touches neither the previous runs nor
the test split, and must not be submitted without renewed private
allocation-manager authentication, reconciled liabilities and the cumulative
₹4,000 cap. Corrected full jobs need newly staged reviewed source hashes,
unique run roots and **48-hour PBS walltimes**; do not reuse the original
24-hour script directives or any previous job IDs. The 15 phase-one jobs
were queued after their pilot and initial accounting gates; no subsequent
submission inherits that authorization. After those runs finish, create a
first report from corrected exact-update validation results only, listing
all five arms by seed (11, 23, 37), accuracy, AUC, update counts,
failures, costs and source revisions. Keep the held-out test blind. A
second, separately gated phase proposes seeds **41, 53 and 67**, locked
here before any launch: run all five arms afresh for each of those seeds,
using the same reviewed protocol and no exploratory checkpoints. Report
phase-one and phase-two results separately before any six-seed aggregate
with prespecified repeated-seed uncertainty; do not silently pool the
original invalid exploratory runs. Phase two requires a new PBS,
financial and data-integrity gate and is not authorized by successful
phase-one submission alone.

For Report 1, select each run's **first epoch maximizing validation
accuracy** and report its validation macro-OVO AUC from that same epoch,
not the independently best AUC. Per architecture, show all three
seed-level cells, including failures or missing jobs, and compute a
descriptive sample mean, sample SD, standard error and two-sided
Student-t 95% interval (two degrees of freedom) only when all three
corrected runs validate.
These are repeated-seed descriptive intervals, not a held-out test
comparison or evidence of architecture superiority. Independently
confirm PBS exit status, 195,320 actual AdamW updates, scheduler/EMA
state and the exact protocol before including any cell. The
`hpc/report_exact_matrix.py` auditor accepts an owner-verified,
timestamped PBS/account ledger and trusted run checkpoints for this
purpose; allocation-manager Cost units remain separate from any INR
charges, which need independent billing evidence. Invoke it with
`--run-root`, `--verified-jobs` and a new `--output` path. The ledger
JSON has top-level `observed_at` (timezone-aware ISO timestamp),
`source_commit` (full reviewed SHA), and `jobs`: exactly 15 entries
with `arm`, `seed`, `job_id`, PBS `state` and, for finished jobs,
`exit_code`. A missing submission uses `state: "missing"` and
`job_id: null`; failed jobs also need an evidence-based
`failure_category`. Optional `cost_units` must be explicitly
reconciled; optional `verified_inr` requires an `inr_evidence` billing
reference. Missing cost evidence stays null rather than being inferred
from allocation units. For Report 2, add the 15 new cells for seeds
41, 53 and 67 to the same owner-verified ledger and run the auditor
with `--six-seeds`: it requires all 30 distinct cells and emits separate
phase-one and phase-two arm/cost summaries plus the six-seed aggregates.
For a complete six-seed arm, use the same sample SD and two-sided
Student-t 95% interval with five degrees of freedom; missing cells
do not receive a pooled interval. Keep the ledger and generated report
owner-only; only use trusted private checkpoint files.

For an internal GDS-only two-by-two ablation, the auditor also emits
`paired_gds_validation_accuracy`: seed-paired L-G minus L-B, W-G minus
W-B, W-G minus L-G, W-B minus L-B, and the difference of the two gate
effects. It reports per-seed values, means, sample SD, standard errors
and descriptive 95% Student-t intervals only when all four GDS arms
validate for every
requested seed; otherwise it lists missing cells without imputing an
effect. In a six-seed report, the three-seed phase-one and phase-two
paired contrasts are additionally kept separate. The official ParT
arm is not part of these contrasts, and the contrasts do not control
for unequal parameter counts.

## Resource and budget gate

Each definition requests PADUM `standard`, one A100 GPU, four CPU cores and
64 GB RAM. The original 15 accepted jobs began with 24-hour definitions and
were subsequently **altered in place** to 48 hours at the user's request.
The corrected, newly named `exact_*` definitions specify 48 hours from the
start; they are for **new empty run directories only**. Never reuse the
original job IDs or old run root. Script directives are not live PBS records.
No new submission, cancellation or alteration is implied by this document.
Queue acceptance does not prove that any GPU has started training, and
installed GPU count is not concurrent per-user entitlement. Inspect PBS
resource assignment, authorization and logs before claiming progress.

[IITD's published PADUM charges](https://oldsupercomputing.iitd.ac.in/?charge)
list the IITD-user **Standard** rate as ₹1 per GPU-hour plus ₹0.10 per
CPU-core-hour. At those published rates, 15 one-GPU/four-core jobs requested
for 48 hours correspond to **₹1,008 nominal** in resource reservations;
an *optional planning* 18% margin makes **₹1,189.44**, not a verified tax
or invoice. Thirty total corrected 48-hour jobs across two phases have
a published nominal reservation bound of **₹2,016**, plus a single
two-hour pilot at **₹2.80**, before earlier work and any actual fees.
PADUM **High** has different rates and is not interchangeable
with Standard. The project has an absolute **₹4,000 cumulative ceiling**,
including the exploratory run, pilots, preparation, authorizations,
comparisons, evaluations and other charges. The allocation manager has an
unresolved authorization-versus-PBS-walltime discrepancy on the exploratory
run; its Cost units must **not** be equated to posted INR. Published rates
alone do not certify remaining account balance or all-in affordability.
Reconcile privately with the account owner before authorizing any
additional spending; a positive allocation-manager Cost-unit balance
alone does not establish a remaining INR budget.

Before any future authorized work, independently confirm the actual
Standard billing category, applicable taxes/fees and posted INR charges;
all running and queued commitments; per-user/project concurrency and
available GPU capacity; immutable code and data hashes; per-arm real-cache
GPU throughput/memory; and conservative full-scope cost including
validation, checkpointing and I/O. Review the current PBS state rather than
assuming this dated launch status remains current. Do not run training on
the login host, queue test evaluation automatically or infer held-out
scores from validation.
