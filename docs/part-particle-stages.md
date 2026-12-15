# ParT particle embeddings: before and after the particle blocks

This is a **separate companion** to the [GDS-ParT five-million-jet training
space](latent-space/index.md). Here one point is **one valid constituent particle**,
not one jet. The model is the reference [Particle Transformer
(ParT)](https://github.com/jet-universe/particle_transformer), not GDS-ParT.
These are simulated JetClass events, not recorded CMS detector data.

[Open the full-resolution comparison](images/part_official_100k_embedding_vs_pre_cls.png)

![Reference ParT particle input embeddings compared with the same particles after eight particle blocks, before class attention. Separate PCA bases are fitted to each stage.](images/part_official_100k_embedding_vs_pre_cls.png)

## What is compared

The same **100,000 particles** are captured twice in one forward pass through
official ParT: immediately after `model.embed` (masked input embedding), and
after `model.blocks[-1]` (the eighth particle attention/FFN block, **before**
class-token attention). Each capture is a 128-channel particle vector. Padding
is excluded. The point color is its **parent jet's** class, not an independently
measured particle class.

The input is the held-out JetClass **test** cache, distinct from the **training**
jets in the GDS-ParT view. JetClass supplies 17 engineered constituent features
and four-vectors, keeping up to the 128 highest-transverse-momentum particles
per jet. Features were reordered for the official ParT input convention with
indices `[0,1,2,3,4,7,8,9,10,11,12,13,14,15,16,5,6]`; the valid-particle
mask accompanied the same inputs through both hooks.

## Selection and projection

The 1,000,000-jet balanced test cache furnished 430 candidate jets per class
with seed 20261215. Traversal continued until at least 10,500 valid particles
were captured per class: 2,810 jets and 105,259 particles were processed.
A second fixed seed, 101, selected **exactly 10,000 valid particles per jet
class**, paired across both capture stages. The figure's two-dimensional views
use all 100,000 paired particles; its three-dimensional views use a separately
fixed seed-42 selection of 3,000 per class (30,000 total), and are labeled as
such in the figure.

PCA was fitted **separately** to each stage's 100,000 centered 128D vectors,
using float64 sample covariance and descending eigenvectors. Scores in the
figure were divided by the square root of the corresponding covariance trace
for display. The first three components retain **63.47%** before the eight
blocks and **46.94%** after. The axes and normalizations are independent:
corresponding positions across panels are **not trajectories** or directly
comparable distances. Apparent separation in a projection is not a measurement
of individual particle importance or a causal physics interpretation.

## Reproducibility and limits

- Official `models/ParT_full.pt` checkpoint from the reference repository:
  SHA-256 `61e752f80d7c237d4b18b97705df416a8518dd9e3d5a78a8bbdeebadd787fec0`.
  The run used `weaver-core==0.4.17`, strict loading after stripping the
  `mod.` key prefix, evaluation mode, and CUDA float16 autocast.
- Cached data: `test_test_all_128`, produced from the held-out JetClass ROOT
  files with this repository's `data/jetclass_cache.py`. Batching sorted
  candidates by particle count (16 jets per batch); results were restored to
  their selected-particle identities.
- Paired 128D arrays, indices, and class labels were saved with this analysis
  as `part_official_test_100k_paired_particle_stages.npz`; they are **not**
  published as website assets. The original extraction was executed as inline
  Python rather than a saved standalone script, so this page describes the
  method but does not claim a runnable reproduction command for this figure.

The main [GDS-ParT latent space](latent-space/index.md) instead captures a
**single classifier-input CLS vector per training jet**, fits a different PCA,
and must not be interpreted as a particle-level before/after comparison.
