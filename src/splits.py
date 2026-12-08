"""Evaluation split protocols."""

from __future__ import annotations

import pandas as pd

LOADS = [0, 1, 2, 3]
SEVERITIES = [0.007, 0.014, 0.021]


def leave_one_load_rounds() -> list[dict]:
    rounds = []
    for held_out in LOADS:
        rounds.append(
            {
                "protocol": "leave_one_load",
                "round": held_out + 1,
                "held_out_load_hp": held_out,
                "train_loads": [load for load in LOADS if load != held_out],
                "label": f"holdout_load_{held_out}hp",
            }
        )
    return rounds


def leave_one_severity_rounds(metadata: pd.DataFrame) -> list[dict]:
    sizes = sorted(
        {
            float(x)
            for x in metadata.get("fault_size_in", pd.Series(dtype=float)).unique()
            if float(x) > 0
        }
    )
    if not sizes:
        sizes = SEVERITIES
    rounds = []
    for i, held in enumerate(sizes, start=1):
        rounds.append(
            {
                "protocol": "leave_one_severity",
                "round": i,
                "held_out_fault_size_in": held,
                "train_sizes": [s for s in sizes if s != held],
                "label": f"holdout_size_{held:.3f}",
            }
        )
    return rounds


def split_by_load(metadata: pd.DataFrame, held_out_load_hp: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = metadata[metadata["load_hp"] != held_out_load_hp].reset_index(drop=True)
    test = metadata[metadata["load_hp"] == held_out_load_hp].reset_index(drop=True)
    return train, test


def split_by_severity(
    metadata: pd.DataFrame, held_out_fault_size_in: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out one fault size; healthy (size 0) always stays in training."""
    size = float(held_out_fault_size_in)
    is_held = metadata["fault_size_in"].astype(float) == size
    train = metadata[~is_held].reset_index(drop=True)
    test = metadata[is_held].reset_index(drop=True)
    return train, test


# Back-compat alias used by older scripts
def split_metadata(metadata: pd.DataFrame, held_out_load_hp: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return split_by_load(metadata, held_out_load_hp)


def assert_metadata_ok(metadata: pd.DataFrame) -> None:
    required = {"recording_id", "class_label", "load_hp", "file_name", "sample_rate_hz"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv missing columns: {sorted(missing)}")
    if metadata["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording_id values in metadata.csv")
    if metadata.empty:
        raise ValueError("metadata.csv is empty")
