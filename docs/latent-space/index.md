# Five million training jets, one latent space

**One point is one simulated JetClass training jet, not a constituent
particle.** Exactly **5,000,000 of the 10,000,000 training jets** are displayed:
a seeded, balanced selection of 500,000 per class. This is the GDS-ParT
classifier-input class-token (CLS) representation, projected from 128
dimensions to three. It is an **in-sample training-set visualization**: it
does not measure held-out accuracy, detector behavior, or a physical distance
between jets.

[Open the full-window interactive 3D space](train_space.html){ .md-button .md-button--primary }
[Compare official ParT particle stages](../part-particle-stages.md){ .md-button }

There are **5,000,000 real generated-dataset jet records** here, exactly
500,000 per class: QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl.
They are *simulated* JetClass jets, **not CMS detector-recorded events**.
The first three principal components explain **23.47%, 14.87%, and 12.89%**
of the **full ten-million-vector training-set** variance respectively,
**51.24% combined**. PCA was fitted to all 10M training vectors **before**
selecting the 5M displayed points. This percentage is not a measurement
of how much variance the selected 5M alone retains.

## Explore

Drag or use arrow keys to rotate; scroll, pinch, the **+ / −** buttons, or
the keyboard + / − keys to zoom. **Orbit** animates the camera; **Reset**
restores its position. Tap/click a point for its **original training-cache
index**, parent jet class, and predicted class. The small axis labels
PC1/PC2/PC3 name directions of greatest variance in 128D, **not** physical
positions. Use **Jet classes · filter** to enable or disable classes: names
and text labels accompany colors so colors alone are not required.
**Class centers in 128D** compares Euclidean distances between means of
the **selected 5M** original 128D vectors, alongside projected 3D means.
A center-to-center distance is not class overlap or model accuracy.

The status distinguishes **GPU-loaded** records from **enabled for drawing**
records. The **MOVING / STILL** line makes the rendering mode explicit.
While moving, the viewer represents every **selected** jet in class-specific
spatial cells; it does not draw individual positions. The 64 × 64 × 64 grid
over the selected PCA coordinate bounds has **76,000 occupied cells** across
the ten classes. Each cell stores the number of jets it represents and the
actual position of one uniformly chosen, seeded member jet. This avoids
putting every dense cell at a regular grid midpoint, which created
misleading straight stripes in the earlier motion view. It is still an
aggregation, not a reconstruction of individual positions. We draw small,
flat, opaque markers rather than stacking large translucent glowing splats.
When motion stops, the viewer redraws **all 5,000,000 individual
enabled point records**. At rest,
many points still occupy the same screen pixels, hide behind closer points,
or fall outside the camera, so “rendered” does **not** mean every point is
individually visible. Filtering helps reveal overlapping class structures.
Dense clouds and 3D perspective can make classes look closer or farther than
they are in 128D.

The experience requires WebGL2 and an HTTP(S) server. It fetches ten
6,000,000-byte float32 coordinate chunks, ten density-cell chunks totaling
**1.216 MB**, a 5,000,000-byte prediction file, and a 20,000,000-byte
original-index mapping: approximately **86.216 MB** of binary data plus
a small HTML file. The GPU holds 60 MB of positions and 1.216 MB of density
cells, besides browser and framebuffer overhead.
A device without sufficient GPU memory,
network bandwidth, or WebGL2 may not display it; errors are shown in the
viewer rather than silently replacing points with a sample. Click picking
tests all enabled point records and may lag on slower GPUs. The point chunks
are for delivery, **not a sample**; density cells aggregate all jet positions
only while the camera moves. The reduction from 10M to 5M is a requested
view selection to reduce clutter and transfer size, **not** a new model
evaluation or a claim that the other five million jets are absent from
the underlying dataset.

## What was measured

The [10-epoch best checkpoint](https://github.com/Avinashistoocool/Gated-Dual-Stream-Particle-Transformer)
at `checkpoints/v2_shared_10M_10ep/best.pt` was loaded with strict matching
of its `model_state` keys (the EMA evaluation state), in evaluation mode.
Its SHA-256 is
`8c07de29eb3e83831000b0edb67614bccb05243c11aaa310b224c3a08a038a6d`;
the checkpoint records zero-based epoch **9**. This is not the unfinished
20-epoch last checkpoint.

For each training jet, `data/jetclass_cache.py` keeps up to the **128
highest-pT constituents** and constructs its 17 particle features and
four-vectors. The existing cached loader pads and masks valid constituents;
`pairwise_features` forms the four pairwise physics inputs. A pre-forward hook
on `model.classifier` captures its actual input,
`final_norm(cls.squeeze(1))`, **one 128D vector per jet**, after the
particle and class-attention blocks and before classification. The hook
checks that applying the classifier to the captured vector reproduces the
forward-pass logits. The original ROOT preprocessing and the cache's features,
four-vectors, labels, and valid-particle counts were checked against one jet
from each of the ten source classes.

Inference processes the complete `train_train_10M_all_128` cache (sourced
from the 100 ROOT files in `train_10M`), batching by constituent count and
writing vectors back to original cache order. It produced 10,000,000 float32
vectors. PCA accumulates
the float64 sums and cross-products of **every** 128D vector in bounded
chunks, eigendecomposes the centered 128 × 128 sample covariance, then
projects **every** vector onto the top three eigenvectors. After projection,
NumPy's `default_rng(20261215)` selects 500,000 unique indices from each
contiguous one-million-jet class block without replacement; each block is
sorted back to original cache order. The selected original indices have
SHA-256 `cc4f532b11116ca078471aed699103c10702e5b2c523b57b26f4bde3a62f2869`.
Original 128D class means and projected class means are recomputed from
**those selected 5M**, not reused from the full training set. Axis signs
are fixed by making each component's largest-magnitude loading positive.
The 128D vectors remain local and are **not uploaded**. Public assets
include only the selected three coordinates, model predictions, and
original cache indices.

For a reproducible extraction with the original checkpoint, complete cache,
and matching ROOT source available locally:

```text
python extract_full_latent.py --split train \
  --checkpoint checkpoints/v2_shared_10M_10ep/best.pt \
  --cache-dir <train_train_10M_all_128> --root-dir <train_10M> \
  --output-dir <full-10M-output> --batch-size 32
python select_training_space.py --source-dir <full-10M-output> \
  --output-dir <selected-5M-output> --seed 20261215
python build_full_latent_space.py --input-dir <selected-5M-output> \
  --output <selected-5M-output>/train_space.html
python -m http.server 8000 --directory <selected-5M-output>
```

Open `http://localhost:8000/train_space.html`. On Windows PowerShell, put
each command on one line and use backslash path separators. The extractor
needs PyTorch, NumPy, uproot and the repository's existing dependencies;
its completion marker and recorded checkpoint/cache fingerprint enable
interrupted inference to resume. CPU inference is possible with `--cpu`,
but ten million jets demand substantial time and about **5.12 GB** for
the intermediate float32 128D vectors before the PCA and export files.
The full-10M fitted PCA mean and three component vectors, selected 5M class
distances, counts/selection seed/index digest, checkpoint digest and
ROOT/cache verification summary are in
the [public provenance file](provenance.json). Original cache and checkpoint
paths in the local analysis metadata are deliberately omitted from the site.

## Interpret carefully

PCA preserves maximal *global linear variance*, not class identity or all
128D distances. The 3D plot discards **48.76%** of total variance. Apparent
color islands, proximity, overplotting and changes under rotation do not
demonstrate a gate effect, causal separation, or generalization. Because the
view contains **training jets**, it should not be used as evidence for
performance on independent jets. See the [technical report](../GDS-ParT_Technical_Report.pdf)
for the model and separately evaluated metrics, and the
[JetClass dataset](https://zenodo.org/records/6619768) for simulation
provenance.

The separate [official ParT particle-stage comparison](../part-particle-stages.md)
shows *particles* from held-out test jets before and after eight particle
blocks in another model. It is not a before/after visualization of these
GDS-ParT training-jet points.
