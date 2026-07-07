"""Command-line arguments for INSID3 inference."""

import argparse

SUPPORTED_DATASETS = [
    "coco", "lvis", "pascal_part", "paco_part",
    "isaid", "isic", "lung", "suim", "permis",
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
        "--tau",
        default=0.6,
        type=float,
        help="Clustering distance threshold",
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
        choices=["vote", "contrastive"],
        help="Candidate-patch localization strategy: 'vote' (default, majority-vote NN "
             "over reference images) or 'contrastive' (soft sim_pos - beta*sim_bg thresholding).",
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