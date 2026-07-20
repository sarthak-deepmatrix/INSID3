"""Command-line arguments for INSID3 inference."""

import argparse

SUPPORTED_DATASETS = [
    "coco", "lvis", "pascal_part", "paco_part",
    "isaid", "isic", "lung", "suim", "permis", "loveda",
]


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("INSID3 inference", add_help=False)

    # Model
    parser.add_argument(
        "--model-size",
        default="large",
        choices=["small", "base", "large"],
        help="DINOv3 backbone size",
    )
    parser.add_argument(
        "--image-size",
        default=1024,
        type=int,
        help="Input image resolution",
    )
    parser.add_argument(
        "--crf-mask-refinement",
        action="store_true",
        help="Enable CRF-based mask refinement.",
    )
    parser.add_argument(
        "--nearest-mask-upsample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upsample the feature-resolution mask with nearest-neighbor interpolation "
             "(default), preserving hard patch-block boundaries and avoiding the bilinear "
             "blur / fine-detail loss. Pass --no-nearest-mask-upsample for the legacy "
             "bilinear-then-rebinarize behavior.",
    )

    # Episode
    parser.add_argument(
        "--shots",
        default=1,
        type=int,
        help="Number of reference images (shots)",
    )

    # Hyperparameters
    parser.add_argument(
        "--svd-comps",
        default=500,
        type=int,
        help="Number of SVD components for positional debiasing",
    )
    parser.add_argument(
        "--target-cluster-distance-threshold",
        default=0.6,
        type=float,
        help="Cosine-distance cutoff for the target's fine-grained agglomerative clustering.",
    )
    parser.add_argument(
        "--merge-thresh",
        default=0.2,
        type=float,
        help="Cluster aggregation threshold",
    )
    parser.add_argument(
        "--candidate-method",
        default="vote",
        choices=["vote", "contrastive", "hybrid_cluster_tbs", "spatial_trap"],
        help="Candidate-patch localization strategy: 'vote' (default, majority-vote NN "
             "over reference images), 'contrastive' (soft sim_pos - beta*sim_bg thresholding), "
             "'hybrid_cluster_tbs' (cluster-centroid positive match minus a target-relevance-"
             "shielded background penalty; scores are thresholded via the adaptive voting_method), "
             "or 'spatial_trap' (Phase-2: keep target patches whose unpenalized NN over the whole "
             "reference image lands inside the purified reference mask).",
    )
    parser.add_argument(
        "--cluster-distance-threshold",
        default=0.3,
        type=float,
        help="[hybrid_cluster_tbs] Cosine-distance cutoff for agglomerating the support "
             "patches into positive-anchor centroids.",
    )
    parser.add_argument(
        "--seed-method",
        default="cross_sim_argmax",
        choices=["cross_sim_argmax", "star", "multi_anchor"],
        help="Seed selection / cluster aggregation topology: 'cross_sim_argmax' (default, "
             "legacy: argmax cross-sim to ref_prototype + area-weighted merge), 'star' (Phase-4 "
             "asymmetric s^cross_k, single argmax seed), or 'multi_anchor' (Phase-4 asymmetric "
             "s^cross_k, threshold seed set with max-pooled intra-similarity — multi-modal safe).",
    )
    parser.add_argument(
        "--sk-fusion-method",
        default="additive",
        choices=["additive", "multiplicative"],
        help="[star/multi_anchor] How the Phase-4 final combined score S_k fuses the "
             "semantic s_patch_k and structural s_intra_k signals: 'additive' (default, "
             "S_k = (1-OMEGA)*s_patch_k + OMEGA*s_intra_k on the raw s_patch_k, no gate) "
             "or 'multiplicative' (historical S_k = SiLU(s_patch_k)*s_intra_k AND-gate).",
    )
    parser.add_argument(
        "--shield-lambda",
        default=1.0,
        type=float,
        help="Shield discount factor λ for the relevance-shielded background penalty in "
             "hybrid_cluster_tbs and the star/multi_anchor seed s^cross penalty: "
             "ReLU(bg_sim - λ*shield). 1.0 = original behavior; <1 suppresses Trojan distractors.",
    )
    parser.add_argument(
        "--purify-min-population",
        default=0.05,
        type=float,
        help="[purification] Minimum cluster population weight w_n=|C_n|/|R| for an in-mask "
             "feature cluster to survive purification (below = CRF/annotation noise).",
    )
    parser.add_argument(
        "--purify-distance-threshold",
        default=0.3,
        type=float,
        help="[purification] Cosine-distance cutoff for agglomerating the raw-mask features "
             "during Semantic Mask Purification.",
    )
    parser.add_argument(
        "--seed-score-threshold",
        default=0.85,
        type=float,
        help="[multi_anchor] Seed-set membership threshold on max(0, s^cross_k); a candidate "
             "cluster joins the seed set when its score meets this (fallback: single argmax).",
    )
    parser.add_argument(
        "--seed-alpha",
        default=0.2,
        type=float,
        help="[star/multi_anchor] Aggregation cutoff on the combined score "
             "S_k = max(0, s_patch_k)·s_intra_k for keeping a candidate cluster.",
    )
    parser.add_argument(
        "--penalty-power",
        default=1.0,
        type=float,
        help="Exponent on the aggregated shielded-top-k background penalty shared by "
             "hybrid_cluster_tbs and the star/multi_anchor seed s_patch: "
             "penalty = beta * (agg_k ReLU(bg_sim - λ*shield))^penalty_power. "
             "1.0 = original behavior; >1 sharpens background suppression.",
    )
    parser.add_argument(
        "--bg-beta",
        default=0.30,
        type=float,
        help="[contrastive] Background penalty weight in sim_final = sim_pos - beta*sim_bg",
    )
    parser.add_argument(
        "--bg-gamma",
        default=0.45,
        type=float,
        help="[contrastive] Candidate threshold: sim_final > gamma",
    )
    parser.add_argument(
        "--bg-top-k",
        default=10,
        type=int,
        help="[contrastive] Number of nearest background patches averaged for sim_bg",
    )
    parser.add_argument(
        "--voting-method",
        default="fixed",
        choices=["fixed", "auto", "gmm", "triangle", "kde", "ki", "otsu"],
        help="[contrastive] Threshold strategy on S = sim_pos - sim_bg: 'fixed' "
             "(default, legacy bg_gamma cutoff) or an unsupervised per-interaction "
             "adaptive threshold (auto/gmm/triangle/kde/ki/otsu).",
    )
    parser.add_argument(
        "--backward-matcher",
        default="exact",
        choices=["exact", "faiss"],
        help="Patch-NN search backend: 'exact' (default, brute-force) or 'faiss' "
             "(GPU IVF-Flat approximate NN). Accelerates the vote backward 1-NN and "
             "the contrastive top-K background search.",
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        default="coco",
        choices=SUPPORTED_DATASETS,
        help="Dataset for evaluation",
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Root directory of datasets",
    )
    parser.add_argument(
        "--fold",
        default=0,
        type=int,
        help="Fold index: for COCO, LVIS, iSAID, PASCAL-Part, PACO-Part",
    )

    # Runtime
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for logs and results",
    )
    parser.add_argument(
        "--exp-name",
        default="insid3-coco",
        help="Run name",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--seed",
        default=0,
        type=int,
        help="Random seed",
    )
    parser.add_argument(
        "--num-workers",
        default=0,
        type=int,
        help="Number of data loading workers",
    )

    return parser