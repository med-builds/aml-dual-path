"""Loading of the M4 escalation inputs (labels, typology buckets, structural trigger features)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

STRUCT_FEATURE_COLS: tuple[str, ...] = (
    "pair_tx_cnt_7d",
    "sender_out_uniq_dst_24h",
    "receiver_in_uniq_src_24h",
    "sender_in_tx_cnt_24h",
    "sender_in_out_amt_ratio_24h",
    "has_recip_7d",
)


def load_split_struct_and_labels(
    split_parquet: Path, feat_parquet: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return ``(labels, pattern_buckets, structural_features)`` for one split.

    Only the ``tx_id`` range of the split is read from the (large) 1-hop feature cache, using
    predicate push-down, so memory is O(split rows) rather than O(all rows).
    Time: O(n_split) after the pushed-down scan; space: O(n_split · |STRUCT_FEATURE_COLS|).
    """
    df = pl.read_parquet(
        split_parquet,
        columns=["tx_id", "from_bank", "to_bank", "is_laundering", "pattern_bucket"],
    )
    tx_min, tx_max = int(df["tx_id"].min()), int(df["tx_id"].max())
    feats = (
        pl.scan_parquet(feat_parquet)
        .filter((pl.col("tx_id") >= tx_min) & (pl.col("tx_id") <= tx_max))
        .select(["tx_id", *STRUCT_FEATURE_COLS])
        .collect()
    )
    joined = df.join(feats, on="tx_id", how="left")
    struct: dict[str, np.ndarray] = {
        "same_bank": (joined["from_bank"] == joined["to_bank"]).cast(pl.Float32).to_numpy(),
    }
    for col in STRUCT_FEATURE_COLS:
        struct[col] = joined[col].to_numpy().astype(np.float32, copy=False)
    labels = joined["is_laundering"].to_numpy().astype(np.int8)
    return labels, joined["pattern_bucket"].to_numpy(), struct
