"""Read-only access to the frozen manuscript max-T result table.

No bootstrap is performed here. The table is population- and study-specific.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_frozen_maxT_results() -> tuple[pd.DataFrame, dict]:
    csv_path = RESULTS_DIR / "joint_maxT_33_contrasts.csv"
    meta_path = RESULTS_DIR / "analysis_metadata.json"
    if not csv_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Frozen max-T result CSV or metadata file is missing.")
    df = pd.read_csv(csv_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if len(df) != 33 or int(meta.get("family_size", -1)) != 33:
        raise ValueError("The archived max-T result does not contain the expected 33-contrast family.")
    if int(meta.get("replicates", -1)) != 20000:
        raise ValueError("The archived max-T metadata does not match the frozen 20,000-replicate protocol.")
    required = {"species", "trait", "contrast", "estimate", "simultaneous_95CI_low",
                "simultaneous_95CI_high", "maxT_FWER_adjusted_p_two_sided",
                "positive_increment_supported"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Frozen max-T result is missing fields: " + ", ".join(sorted(missing)))
    return df, meta
