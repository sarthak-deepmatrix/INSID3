<div align="center">

# INSID3 — `hybrid_tbs` production fork

Training-Free In-Context Segmentation with DINOv3

</div>

Given one or more annotated reference crops, segment the same class in a fresh
target image — entirely within a single frozen DINOv3 backbone. No fine-tuning,
no segmentation decoder, no auxiliary models.

> **This is a production fork, not upstream INSID3.** Upstream ships several
> interchangeable strategies behind config switches. This tree implements exactly
> **one** pipeline — the one documented end-to-end in the parent repo's
> `docs/APPROACH.md` — and nothing else. There is no `candidate_method`,
> `seed_method`, `voting_method`, or `sk_fusion_method` to choose: the approach
> *is* the code.
>
> The benchmark harness (`datasets/`, `inference_*.py`, `opts.py`, eval metrics),
> the standalone CLIs, and the semantic-correspondence path are **not** part of
> this fork. The supported entry points are the parent repo's
> `process_input.py` / `process_target.py`.
>
> For the original research code, paper results, and the Colab demo, see
> [upstream INSID3](https://visinf.github.io/INSID3/).

## The pipeline

| Stage | Module | What it does |
|---|---|---|
| Encode + debias | `models/insid3.py` | DINOv3 features, L2-normalized, projected off a positional subspace (§2) |
| Purify | `utils/clustering.py` | Cluster in-mask reference patches, drop low-population modes → multi-modal anchors (§3) |
| Score + select candidates | `utils/scoring.py`, `utils/candidate.py` | `positive − shielded penalty` per patch, then GMM component assignment (§4) |
| Cluster the target | `utils/clustering.py` | Agglomerative partition of the target grid (§5) |
| Seed + aggregate | `utils/seeds.py` | Per-cluster score, seed set, intra-similarity, fusion, guarded 2-means (§6) |
| Threshold rules | `utils/gmm.py` | The 1-D GMM fit and the decision rules built on it |

§n refer to sections of `docs/APPROACH.md`, which carries the equations and the
rationale behind every constant.

## Layout

```
INSID3/
├── models/
│   ├── __init__.py        build_insid3, maybe_compile_encoder, encoder weights table
│   └── insid3.py          the model: encode, debias, segment, segment_stream, SeedParams
├── utils/
│   ├── candidate.py       reference banks + per-tile candidate mask
│   ├── scoring.py         the hybrid_cluster_tbs score (torch-only)
│   ├── seeds.py           seed selection + cluster aggregation
│   ├── gmm.py             1-D GMM, analyze_scores, calibrated threshold, guarded 2-means
│   ├── clustering.py      cosine distance, linkage pool, prototypes, purification
│   ├── data.py            transforms, image/mask loading, mask downsampling
│   └── refinement.py      mask upsampling
├── reference_bundle.py    portable encoded-reference bundles (export / merge / info)
└── _linkage_worker.py     dependency-light worker for the clustering process pool
```

## Import contract

`INSID3` is a normal Python package. Import it from the project root:

```python
from INSID3.models import build_insid3, SeedParams
```

No `sys.path` manipulation and no merging of package `__path__`s: the parent
repo's `utils` package and this one coexist because this one is only ever
reached as `INSID3.utils`.

## Tuning

Every knob is a keyword argument to `build_insid3`; the seed/aggregation
constants are grouped into `SeedParams`. The parent's `SegmentConfig` maps its
JSON onto both via `to_insid3_kwargs()`.

The one to know first: **`seed_confidence_floor` (0.43)**. It has no fallback — a
tile where no cluster clears it returns an empty mask even when candidate patches
were found. When a tile is unexpectedly blank, check `model.last_diagnostics`
before anything else; its `kmeans_info["reason"]` names which branch of the final
threshold fired.

> **Reference count no longer bounds memory.** Purification (§3) runs
> unconditionally in this fork, and it used to pool every masked reference patch into
> one O(N²) cosine-distance matrix — a single `X @ X.T` allocation that, with dozens
> of full-resolution references, could exceed a GPU's total memory outright and
> capped the usable reference set at roughly 5–10 tiles.
>
> It is now clustered **per reference, then merged across references**
> (`compute_purified_reference`). Each reference is an `h × w` patch grid, so a
> level-1 clustering is bounded by `h*w` (4096 at the default `image_size=1024`)
> *regardless of how many references there are* — the same problem size as the
> per-tile target clustering, farmed to the same process pool. Level 2 then clusters
> the level-1 cluster means, which is small. Peak memory is independent of the
> reference count and cost falls from `N²` to `Σ_s n_s²`, roughly `N²/S`.
>
> Measured on CPU with 3 synthetic modes, comparing against the old pooled code:
> 55× faster at S=32 with identical anchors and identical purified-patch counts;
> S=100 at the full 64×64 grid (N=204,800 foreground patches) completes in ~15 s,
> where the pooled version would have needed an 84 GiB condensed array.
>
> The partition is an approximation, not a reproduction: patches in different
> references meet only at level 2, via their cluster means, and because the distance
> between two means is ≤ the mean pairwise distance average-linkage would use, level 2
> merges slightly more readily than pooling. It loses marginal modes rather than
> inventing them, and well-separated modes are unaffected. A single contributing
> reference skips level 2 and reproduces the old result exactly.

### Clustering precision

Clustering matmuls run in **bf16 on CUDA** (`amp_clustering`, default on), by explicit
cast in `utils/clustering.py` rather than autocast — so it applies on every path,
independent of `amp_downstream`. Reductions accumulate in fp32 and nothing leaves the
module in bf16; scipy's `linkage` still receives fp32 (and widens to fp64).
`compute_ref_prototype` is excluded, because it is serialized into reference bundles.

Measured on an L40S with synthetic 384-d features:

| | result |
|---|---|
| peak clustering VRAM | **~11% lower** (n=8000: 999 → 882 MiB) |
| speed | **no change** (78.0 → 77.1 ms/call) |
| partition, clusters separated vs. threshold | **ARI 1.0**, usually label-identical |
| partition, near-tied *at* the threshold | ARI ≈ 0.89, and no worse against ground truth |

Two things worth knowing. The memory win is small because peak is set by
`torch.triu_indices`' int64 pair list (4·N² bytes, *larger* than the fp32 similarity
matrix), which bf16 does not touch — replacing that index build is the bigger saving
still on the table, and it is what actually bounds the reference count above. And there
is no speedup at all: the step is bound by the index build, the gather and the D2H copy,
not by the matmul.

Because merges near the cut can reorder, partitions are **not bit-reproducible against
fp32**. Set `amp_clustering: false` when diffing a run against a pre-bf16 baseline.
Candidate scoring (`utils/candidate.py`) and seed scoring stay fp32 deliberately; do not
widen this policy there.

## Reference bundles

A bundle stores the *encoded reference core* — features, masks, prototype — plus
the encode fingerprint (`model_size`, `image_size`, `svd_comps`, `amp_encoder`),
and, since v2, the *derived* context `derive_reference_context` produces: the
candidate centroids, purification anchors and background bank.

Carrying the derived half is what keeps the reference clustering a one-time cost.
It depends on nothing about the target, but it is the priciest CPU work in the
reference path — two agglomerative clusterings — and every
consumer used to redo it. It does depend on four knobs a target run may change
(`cluster_distance_threshold`, `purify_distance_threshold`,
`purify_min_population`, `amp_clustering`), so the bundle records them under
`DERIVED_PARAM_KEYS`. Consumers call `restore_derived(ctx, model)`: `True` means
the block was reused, `False` is a cache miss (a v1 bundle, or different knobs)
and the caller falls back to `model.derive_reference_context(ctx)`. Since that is
the same function that built the block, the two paths cannot disagree.

`merge_bundles` drops the block — each input's clustering describes its own
support set, not the concatenation — so a merged bundle re-derives once on first
use.

## Why it works

Two observations about DINOv3 features:

1. **Dense DINOv3 features induce a structured decomposition of the scene.**
   Clustering them yields coherent object- and part-level regions with no
   supervision — this is what §5 exploits to carry a confident patch's decision
   across to its neighbours.
2. **DINOv3 also responds to absolute image position.** A patch on an object's
   edge activates both the matching object in the target *and* the corresponding
   region of the frame. PCA on low-semantic-content images shows this effect
   lives in a stable low-dimensional subspace, so it can be removed
   training-free: identify the positional component and project onto its
   orthogonal complement, suppressing coordinate-driven responses while
   preserving semantics (§2).

## Citation

If you use this work, please cite the original paper:

```bibtex
@inproceedings{cuttano2026insid3,
  title     = {{INSID3}: Training-Free In-Context Segmentation with {DINOv3}},
  author    = {Claudia Cuttano and Gabriele Trivigno and Christoph Reich and Daniel Cremers and Carlo Masone and Stefan Roth},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements

Upstream [INSID3](https://visinf.github.io/INSID3/) by Claudia Cuttano, Gabriele
Trivigno, Christoph Reich, Daniel Cremers, Carlo Masone, and Stefan Roth
(CVPR 2026). This fork retains the model and removes the benchmark suite.

Built on:
- [DINOv3](https://github.com/facebookresearch/dinov3)
- [Matcher](https://github.com/aim-uofa/Matcher)

See `LICENSE`.
