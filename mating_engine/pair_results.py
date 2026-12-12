#!/usr/bin/env python3
"""Summarise completed five-fold SNP-pair predictive evaluations.

This module performs only lightweight post-processing. It does not nominate
SNP pairs, refit REML models, rerun cross-validation, or calculate SNP-level
significance/FDR. It applies the prespecified five-of-five positive predictive
increment rule to an existing per-pair/per-fold result table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "trait": ("trait", "phenotype"),
    "type": ("type", "kernel_type", "interaction_type"),
    "snp_i": ("snp_i", "marker_i", "snp1", "marker1"),
    "snp_j": ("snp_j", "marker_j", "snp2", "marker2"),
    "fold": ("seed", "fold", "split", "validation_fold"),
    "delta": ("d_vs_AGG", "delta_pcc", "delta_pcc_pair", "delta", "increment"),
}


def _resolve_columns(frame: pd.DataFrame) -> dict[str, str]:
    lower = {str(c).strip().lower(): str(c) for c in frame.columns}
    resolved = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower:
                resolved[target] = lower[alias.lower()]
                break
    missing = [k for k in ("trait", "snp_i", "snp_j", "fold", "delta") if k not in resolved]
    if missing:
        raise ValueError(
            "Pair-level input is missing required fields: " + ", ".join(missing)
            + ". Required fields are trait, snp_i, snp_j, fold/seed, and d_vs_AGG/delta_pcc."
        )
    return resolved


def _normalise_chromosome(value) -> str:
    text = str(value).strip().lower()
    if text.startswith("chr"):
        text = text[3:]
    return text


def _truthy(value) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "trans", "interchromosomal"}:
        return True
    if text in {"0", "false", "f", "no", "n", "cis", "intrachromosomal"}:
        return False
    return None


def summarise_pair_folds(frame: pd.DataFrame, expected_folds: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (all-pair summary, formally eligible subset, audit metadata).

    A pair is predictively retained only if it has exactly `expected_folds`
    distinct validation folds and a finite positive increment in every fold.
    Formal interchromosomal routing additionally requires type MULT and an
    explicit trans-chromosomal indicator (or chromosome columns) confirming
    that the pair is interchromosomal. Trait-level aggregate epistasis
    admission is a separate gate and is not inferred here.
    """
    if expected_folds != 5:
        raise ValueError("The ADEPT manuscript protocol fixes the pair-validation count at five.")
    if frame.empty:
        raise ValueError("The uploaded pair-evaluation table is empty.")

    cols = _resolve_columns(frame)
    data = frame.copy()
    data["_trait"] = data[cols["trait"]].astype(str)
    data["_snp_a"] = data[cols["snp_i"]].astype(str)
    data["_snp_b"] = data[cols["snp_j"]].astype(str)
    data["_fold"] = data[cols["fold"]].astype(str)
    data["_delta"] = pd.to_numeric(data[cols["delta"]], errors="coerce")
    type_col = cols.get("type")
    data["_type"] = data[type_col].astype(str).str.upper() if type_col else "UNKNOWN"

    # SNP pairs are unordered; canonicalise the key while retaining source labels.
    pair_keys = data.apply(lambda r: tuple(sorted((r["_snp_a"], r["_snp_b"]))), axis=1)
    data["_pair_a"] = [x[0] for x in pair_keys]
    data["_pair_b"] = [x[1] for x in pair_keys]
    group_cols = ["_trait", "_type", "_pair_a", "_pair_b"]

    if data.duplicated(group_cols + ["_fold"]).any():
        dup = data.loc[data.duplicated(group_cols + ["_fold"], keep=False), group_cols + ["_fold"]]
        raise ValueError("Duplicate pair/fold records detected; resolve duplicates before summarising.\n" + dup.head(10).to_string(index=False))

    trans_col = next((str(c) for c in frame.columns if str(c).strip().lower() == "is_trans"), None)
    chr_i_col = next((str(c) for c in frame.columns if str(c).strip().lower() in {"chr_i", "chrom_i", "chr1", "chrom1"}), None)
    chr_j_col = next((str(c) for c in frame.columns if str(c).strip().lower() in {"chr_j", "chrom_j", "chr2", "chrom2"}), None)

    records = []
    for (trait, typ, snp_a, snp_b), g in data.groupby(group_cols, sort=True, dropna=False):
        n_rows = len(g)
        n_folds = g["_fold"].nunique()
        n_finite = int(np.isfinite(g["_delta"]).sum())
        n_positive = int((np.isfinite(g["_delta"]) & (g["_delta"] > 0)).sum())
        complete = n_rows == expected_folds and n_folds == expected_folds and n_finite == expected_folds
        retained = bool(complete and n_positive == expected_folds)

        trans_values = []
        if trans_col:
            trans_values = [_truthy(v) for v in g[trans_col].tolist()]
        elif chr_i_col and chr_j_col:
            trans_values = [_normalise_chromosome(a) != _normalise_chromosome(b)
                            for a, b in zip(g[chr_i_col], g[chr_j_col])]
        if len(trans_values) == expected_folds and all(v is True for v in trans_values):
            trans_status = "TRANS"
        elif len(trans_values) == expected_folds and all(v is False for v in trans_values):
            trans_status = "CIS"
        elif trans_values:
            trans_status = "MIXED_OR_UNKNOWN"
        else:
            trans_status = "UNVERIFIED"
        formal_type = str(typ).upper() in {"MULT", "MULT_T"}
        formal_eligible = bool(retained and formal_type and trans_status == "TRANS")
        d = g["_delta"].to_numpy(dtype=float)
        finite = d[np.isfinite(d)]
        records.append({
            "trait": trait, "type": typ, "snp_i": snp_a, "snp_j": snp_b,
            "n_evaluations": n_rows, "n_unique_folds": n_folds,
            "n_finite_increments": n_finite, "n_positive_increments": n_positive,
            "mean_delta_PCC": float(finite.mean()) if len(finite) else np.nan,
            "minimum_delta_PCC": float(finite.min()) if len(finite) else np.nan,
            "maximum_delta_PCC": float(finite.max()) if len(finite) else np.nan,
            "five_of_five_retained": retained,
            "chromosome_status": trans_status,
            "formal_routing_eligible_pending_trait_gate": formal_eligible,
        })

    summary = pd.DataFrame(records)
    if summary.empty:
        raise ValueError("No pair groups could be summarised from the uploaded file.")
    formal = summary[summary["formal_routing_eligible_pending_trait_gate"]].copy()
    audit = {
        "input_rows": int(len(frame)),
        "candidate_pairs": int(len(summary)),
        "five_of_five_retained": int(summary["five_of_five_retained"].sum()),
        "formal_routing_eligible_pending_trait_gate": int(len(formal)),
        "expected_validation_folds": expected_folds,
        "delta_column": cols["delta"],
        "fold_column": cols["fold"],
        "trans_status_available": bool(trans_col or (chr_i_col and chr_j_col)),
        "interpretation": "Predictive prioritisation only; not a SNP-level significance test or FDR-controlled discovery. Formal routing also requires the trait-level aggregate epistatic component to have been admitted by the separate ADEPT decision rule.",
    }
    return summary, formal, audit


def summarise_pair_file(input_csv: str | Path, output_dir: str | Path) -> dict:
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(input_csv)
    summary, formal, audit = summarise_pair_folds(frame)
    summary.to_csv(output_dir / "pair_retention_summary.csv", index=False)
    formal.to_csv(output_dir / "selected_pairs_5of5_interchromosomal.csv", index=False)
    pd.Series(audit).to_json(output_dir / "pair_retention_audit.json", indent=2)
    return audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Existing per-pair/per-fold CSV; no model fitting is performed")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(summarise_pair_file(args.input, args.out))
