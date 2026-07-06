"""Flag-gated diagnostic logging for the INSID3 contrastive voting scorer.

Captures, per interaction, the per-target-patch similarity statistics needed to
re-evaluate BOTH the current asymmetric margin (any gamma/beta) and the proposed
symmetric top-K score (any K <= 32, temperature, tau) offline — without
re-running the model or storing the reference banks. See
``INSID3.models.insid3.INSID3._log_voting_diagnostics`` for the capture site.

Enabled with ``INSID3_LOG=1`` (default OFF; the scorer pays exactly one flag
check when off). Output goes to ``INSID3_LOG_DIR`` (default
``/tmp/ai-dino-data/dev/insid3_logs``):

  {timestamp}_{interaction_id}.npz   per-target arrays + a ``meta`` JSON string
  index.jsonl                        one scalar-metadata line per interaction

Disk is bounded: logging stops (with a single warning) after MAX_BYTES or
MAX_INTERACTIONS, whichever is hit first. ``log_interaction`` never raises —
a failed write is logged and swallowed so it can never fail a request.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

import numpy as np

logger = logging.getLogger("insid3.logging")

ENV_FLAG = "INSID3_LOG"
DEFAULT_LOG_DIR = "/tmp/ai-dino-data/dev/insid3_logs"
TOP_K_LOG = 32                    # Kf = Kb: logged top-K width (superset of runtime K)
MAX_BYTES = 500 * 1024 * 1024     # 500 MB cap on total .npz size
MAX_INTERACTIONS = 2000           # or this many interactions, whichever first

# Lazily-initialised usage counters so the cap survives across interactions in
# one process and picks up files left by earlier sessions in the same dir.
_state = {"scanned": False, "n": 0, "bytes": 0, "cap_warned": False}


def enabled() -> bool:
    """True when diagnostic logging is switched on (INSID3_LOG=1)."""
    return os.environ.get(ENV_FLAG, "0") == "1"


def log_dir() -> str:
    return os.environ.get("INSID3_LOG_DIR", DEFAULT_LOG_DIR)


def new_interaction_id() -> str:
    return uuid.uuid4().hex


def _scan_existing(d: str) -> None:
    _state["scanned"] = True
    try:
        for name in os.listdir(d):
            if name.endswith(".npz"):
                _state["n"] += 1
                _state["bytes"] += os.path.getsize(os.path.join(d, name))
    except FileNotFoundError:
        pass


def _cap_reached() -> bool:
    if _state["n"] >= MAX_INTERACTIONS or _state["bytes"] >= MAX_BYTES:
        if not _state["cap_warned"]:
            _state["cap_warned"] = True
            logger.warning(
                "insid3 log cap reached (%d interactions, %.1f MB >= limits "
                "%d / %.0f MB) — further interactions will NOT be logged",
                _state["n"], _state["bytes"] / 2**20,
                MAX_INTERACTIONS, MAX_BYTES / 2**20,
            )
        return True
    return False


def log_interaction(arrays: dict, meta: dict) -> str | None:
    """Write one interaction: a compressed .npz plus an index.jsonl line.

    ``arrays`` are the per-target numpy arrays (pos_sim, topk_fg_sims,
    topk_bg_sims, label, ...); ``meta`` is the scalar metadata dict, also
    embedded in the .npz under the key ``meta`` as a JSON string so each shard
    is self-contained. Returns the .npz path, or None if capped/failed.
    Never raises.
    """
    try:
        d = log_dir()
        os.makedirs(d, exist_ok=True)
        if not _state["scanned"]:
            _scan_existing(d)
        if _cap_reached():
            return None

        ts = datetime.now(timezone.utc)
        meta = dict(meta)
        meta.setdefault("interaction_id", new_interaction_id())
        meta.setdefault("timestamp_utc", ts.isoformat())

        fname = f"{ts.strftime('%Y%m%dT%H%M%S%fZ')}_{meta['interaction_id']}.npz"
        path = os.path.join(d, fname)
        with open(path, "wb") as f:
            np.savez_compressed(f, meta=json.dumps(meta), **arrays)
        with open(os.path.join(d, "index.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")

        _state["n"] += 1
        _state["bytes"] += os.path.getsize(path)
        return path
    except Exception:  # noqa: BLE001 — logging must never fail the request
        logger.exception("insid3 diagnostic logging failed; continuing")
        return None


def attach_label(npz_path: str, label: np.ndarray) -> None:
    """Post-hoc: overwrite a shard's ``label`` with accepted-mask membership.

    The scorer runs before any mask is accepted, so shards are written with
    label = -1; the serving layer can call this once the user accepts a mask
    (label: int8[T], 1 = patch inside accepted mask, 0 = outside).
    """
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if label.shape[0] != data["pos_sim"].shape[0]:
        raise ValueError(
            f"label length {label.shape[0]} != T {data['pos_sim'].shape[0]}")
    data["label"] = label.astype(np.int8)
    with open(npz_path, "wb") as f:
        np.savez_compressed(f, **data)
