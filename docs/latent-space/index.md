# Ten million training jets, one latent space

**One point is one simulated JetClass training jet, not a constituent
particle.** This is the GDS-ParT classifier-input class-token (CLS)
representation, projected from 128 dimensions to three. It is an **in-sample
training-set visualization**: it does not measure held-out accuracy, detector
behavior, or a physical distance between jets.

[Open the full-window interactive 3D space](train_space.html){ .md-button .md-button--primary }
[Compare official ParT particle stages](../part-particle-stages.md){ .md-button }

There are **10,000,000 real generated-dataset jet records** here, exactly
1,000,000 per class: QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl.
They are *simulated* JetClass jets, **not CMS detector-recorded events**.
The first three principal components explain **23.47%, 14.87%, and 12.89%**
of variance respectively, **51.24% combined**. PCA was fitted to the entire
ten-million-vector training set, not to a displayed subset.

## Explore

Drag or use arrow keys to rotate; scroll, pinch, the **+ / −** buttons, or
the keyboard + / − keys to zoom. **Orbit** animates the camera; **Reset**
restores its position. Tap/click a point for its training-cache index, parent
jet class, and predicted class. Use **Classes / filter** to enable or disable
classes; **Compare class centers / 128D** reports Euclidean distances between
class mean vectors in the *original* 128D space, alongside the 3D projected
center distance. A center-to-center distance is not a class-overlap statistic
or a model performance measure.

The status distinguishes **GPU-loaded** records from **enabled for drawing**
records. During motion, the viewer represents **every enabled jet** using
class-preserving spatial density cells, rather than discarding 99% of the
points. The 64 × 64 × 64 grid over the full PCA coordinate bounds contains
**94,841 occupied cells** across the ten classes: each stores the mean
position and count of every jet in its cell. Cell size and opacity indicate
density but do not display individual positions. When motion stops, the
viewer redraws **all 10,000,000 individual enabled point records**. At rest,
many points still occupy the same screen pixels, hide behind closer points,
or fall outside the camera, so “rendered” does **not** mean every point is
individually visible. Filtering helps reveal overlapping class structures.
Dense clouds and 3D perspective can make classes look closer or farther than
they are in 128D.

The experience requires WebGL2 and an HTTP(S) server. It fetches ten
12,000,000-byte float32 coordinate chunks, ten density-cell chunks totaling
**1.52 MB**, and a 10,000,000-byte prediction file: approximately **131.52 MB**
of binary data, plus a small HTML file. The GPU holds 120 MB of positions
and 1.52 MB of density cells, besides browser and framebuffer overhead.
A device without sufficient GPU memory,
network bandwidth, or WebGL2 may not display it; errors are shown in the
viewer rather than silently replacing points with a sample. Click picking
tests all enabled point records and may lag on slower GPUs. The point chunks
are for delivery, **not a sample**; density cells aggregate all jet positions
only while the camera moves. Retaining 10M rather than reducing to 5M is
feasible on the tested browser; the measured slowdown came from motion
rendering, not a failed GPU-memory allocation.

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
vectors; no class or jet was selected for the public view. PCA accumulates
the float64 sums and cross-products of **every** 128D vector in bounded
chunks, eigendecomposes the centered 128 × 128 sample covariance, then
projects **every** vector onto the top three eigenvectors. The displayed
positions are the resulting float32 coordinates; axis signs are fixed by
making each component's largest-magnitude loading positive. The 128D vectors
remain local and are **not uploaded** to the site. Public assets include only
the three coordinates per jet and optional model-prediction byte.

For a reproducible extraction with the original checkpoint, complete cache,
and matching ROOT source available locally:

```text
python extract_full_latent.py --split train \
  --checkpoint checkpoints/v2_shared_10M_10ep/best.pt \
  --cache-dir <train_train_10M_all_128> --root-dir <train_10M> \
  --output-dir <output-directory> --batch-size 32
python build_full_latent_space.py --input-dir <output-directory> \
  --output <output-directory>/train_space.html
python -m http.server 8000 --directory <output-directory>
```

Open `http://localhost:8000/train_space.html`. On Windows PowerShell, put
each command on one line and use backslash path separators. The extractor
needs PyTorch, NumPy, uproot and the repository's existing dependencies;
its completion marker and recorded checkpoint/cache fingerprint enable
interrupted inference to resume. CPU inference is possible with `--cpu`,
but ten million jets demand substantial time and about **5.12 GB** for
the intermediate float32 128D vectors before the PCA and export files.
The fitted PCA mean and three component vectors, class distances,
split/counts, checkpoint digest and ROOT/cache verification summary are in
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
