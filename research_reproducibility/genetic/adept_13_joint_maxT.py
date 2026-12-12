#!/usr/bin/env python3
"""Joint max-T bootstrap CIs for the 33 pre-specified component increments.

Uses only frozen prediction files in the three existing experiment-13 archives.
No model refitting. Bootstrap resamples test individuals within identical
trait-observation-pattern strata, using the same resampled individuals across
all traits, models, and matched fits within each species. Species are resampled
independently. Inference is conditional on the fitted models.

Dependencies: numpy, pandas (Python >=3.9)
"""
from __future__ import annotations
import argparse, gzip, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def resolve_source(name: str, legacy_path: str) -> str:
    here = Path(__file__).resolve().parent
    bundle_root = here.parent if here.name == "code" else here
    bundled = bundle_root / "source_archives" / name
    if bundled.exists():
        return str(bundled)
    if Path(legacy_path).exists():
        return legacy_path
    # Defer the missing-input error until an actual analysis is requested.
    # This keeps --help and source inspection usable without bundling
    # individual-level study archives in the public software repository.
    return str(bundled)

SOURCES = {
    "Duroc pig": (resolve_source("13_fixed_ci_duroc.zip", "/mnt/data/files/13_fixed_ci_duroc.zip"), ["A", "AD", "ADE"]),
    "Hyriopsis cumingii": (resolve_source("13_fixed_ci_hcu.zip", "/mnt/data/files/13_fixed_ci_hcu(1).zip"), ["A", "AD", "ADE"]),
    "Rice": (resolve_source("13_fixed_ci_rice.zip", "/mnt/data/files/13_fixed_ci_rice.zip"), ["A", "AE"]),
}


def read_archive(path: str):
    z = zipfile.ZipFile(path)
    pred = pd.read_csv(gzip.GzipFile(fileobj=io.BytesIO(z.read("predictions.csv.gz"))))
    fits = pd.read_csv(z.open("fit_summary.csv"))
    fixed = pd.read_csv(z.open("fixed_test_CI.csv"))
    return pred, fits, fixed


def weighted_corr(W: np.ndarray, y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Weighted Pearson correlations; return B x number-of-columns."""
    W = np.asarray(W, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    sw = W.sum(axis=1)
    sy = W @ y
    sy2 = W @ (y * y)
    sx = W @ X
    sx2 = W @ (X * X)
    sxy = W @ (X * y[:, None])
    inv = 1.0 / sw
    cov = sxy - sx * (sy * inv)[:, None]
    vx = sx2 - sx * sx * inv[:, None]
    vy = sy2 - sy * sy * inv
    den = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy[:, None], 0.0))
    out = np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)
    return out


def make_trait_arrays(pred: pd.DataFrame, trait: str, models: list[str]):
    d = pred[pred.trait == trait].copy()
    seeds = sorted(d.seed.unique().tolist())
    ids = sorted(d.id.unique().tolist(), key=lambda x: str(x))
    pivot = d.pivot(index="id", columns=["seed", "model"], values="pred")
    pivot = pivot.reindex(index=ids)
    expected_cols = [(s, m) for s in seeds for m in models]
    pivot = pivot.reindex(columns=pd.MultiIndex.from_tuples(expected_cols, names=["seed", "model"]))
    if pivot.isna().any().any():
        raise ValueError(f"Missing predictions in {trait}")
    ytab = d.groupby("id").y.agg(["min", "max"]).reindex(ids)
    if not np.allclose(ytab["min"], ytab["max"], rtol=0, atol=1e-12):
        raise ValueError(f"Observed y changes across fits/models in {trait}")
    y = ytab["min"].to_numpy(dtype=float)
    X = pivot.to_numpy(dtype=float)
    # Verify each seed/model has the same n and the same IDs (pivot enforces this).
    return ids, y, X, seeds


def trait_contrasts(species: str, trait: str, models: list[str], seeds: list[int],
                    corr: np.ndarray):
    # corr shape: B x (n_seeds * n_models); first average matched-fit PCCs.
    B = corr.shape[0]
    r = corr.reshape(B, len(seeds), len(models)).mean(axis=1)
    out = {}
    if models == ["A", "AD", "ADE"]:
        out[(species, trait, "Dominance (AD - A)")] = r[:, 1] - r[:, 0]
        out[(species, trait, "Epistasis (ADE - AD)")] = r[:, 2] - r[:, 1]
    elif models == ["A", "AE"]:
        out[(species, trait, "Epistasis (AE - A)")] = r[:, 1] - r[:, 0]
    else:
        raise ValueError(models)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--outdir", default="/mnt/data/ADEPT_13_joint_FWER")
    args = ap.parse_args()
    B = args.replicates
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    point_rows = []
    boot_by_key = {}
    diagnostics = []
    source_check_rows = []

    for sidx, (species, (path, models)) in enumerate(SOURCES.items()):
        pred, fits, fixed = read_archive(path)
        traits = pred.trait.drop_duplicates().tolist()
        if fits.valid.astype(bool).sum() != len(fits):
            raise ValueError(f"Invalid fits found in {species}")
        nseeds = fits.seed.nunique()
        if nseeds != 20:
            raise ValueError(f"Expected 20 matched fits in {species}, got {nseeds}")

        trait_data = {}
        id_sets = {}
        for trait in traits:
            ids, y, X, seeds = make_trait_arrays(pred, trait, models)
            trait_data[trait] = (ids, y, X, seeds)
            id_sets[trait] = set(ids)
            if len(seeds) != 20:
                raise ValueError(f"{species} {trait}: expected 20 seeds")

            # Point estimates from stored predictions.
            C = np.corrcoef(np.column_stack([y, X]), rowvar=False)[0, 1:]
            C = C.reshape(len(seeds), len(models))
            mean_r = C.mean(axis=0)
            if models == ["A", "AD", "ADE"]:
                contrasts = {
                    "Dominance (AD - A)": mean_r[1] - mean_r[0],
                    "Epistasis (ADE - AD)": mean_r[2] - mean_r[1],
                }
            else:
                contrasts = {"Epistasis (AE - A)": mean_r[1] - mean_r[0]}
            for contrast, val in contrasts.items():
                point_rows.append({"species": species, "trait": trait, "contrast": contrast,
                                   "estimate": float(val), "n_test": len(ids),
                                   "n_fits": len(seeds), "models": "+".join(models)})
                # Compare with the archive's independently calculated point estimate.
                metric = "delta_AD-A" if contrast.startswith("Dominance") else ("delta_ADE-AD" if models[-1] == "ADE" else "delta_AE-A")
                old = fixed[(fixed.trait == trait) & (fixed.scheme == "individual_reference") & (fixed.metric == metric)]
                if len(old) != 1:
                    raise ValueError(f"Expected one archived point for {species} {trait} {metric}; got {len(old)}")
                old_point = float(old.point.iloc[0])
                source_check_rows.append({"species": species, "trait": trait, "contrast": contrast,
                                          "recomputed_point": float(val), "archived_point": old_point,
                                          "abs_difference": abs(float(val)-old_point)})

        # Shared individual bootstrap: stratify by trait-observation pattern.
        union_ids = sorted(set.union(*id_sets.values()), key=lambda x: str(x))
        id_to_col = {x:i for i,x in enumerate(union_ids)}
        pattern_groups = {}
        for ident in union_ids:
            pattern = tuple(t for t in traits if ident in id_sets[t])
            pattern_groups.setdefault(pattern, []).append(ident)
        W = np.zeros((B, len(union_ids)), dtype=np.int16)
        rng = np.random.default_rng(args.seed + sidx * 100003)
        for pattern, members in pattern_groups.items():
            cols = np.array([id_to_col[x] for x in members], dtype=int)
            # Fixed stratum size in each replicate; same sampled IDs are used for all traits.
            counts = rng.multinomial(len(members), np.full(len(members), 1.0/len(members)), size=B)
            W[:, cols] = counts.astype(np.int16)
        # Verify every trait retains its original test-set size in every bootstrap replicate.
        for trait in traits:
            cols = np.array([id_to_col[x] for x in trait_data[trait][0]], dtype=int)
            expected_n = len(cols)
            if not np.all(W[:, cols].sum(axis=1) == expected_n):
                raise AssertionError(f"Bootstrap did not preserve n for {species} {trait}")

        for trait in traits:
            ids, y, X, seeds = trait_data[trait]
            cols = np.array([id_to_col[x] for x in ids], dtype=int)
            # Process in chunks to bound memory.
            trait_boot = {}
            for start in range(0, B, args.chunk):
                stop = min(start + args.chunk, B)
                corr = weighted_corr(W[start:stop, :][:, cols], y, X)
                if not np.isfinite(corr).all():
                    raise ValueError(f"Non-finite bootstrap correlation: {species} {trait}")
                trait_boot[start:stop] = corr
            corr_all = np.vstack([trait_boot[k] for k in sorted(trait_boot)])
            dct = trait_contrasts(species, trait, models, seeds, corr_all)
            for key, arr in dct.items():
                boot_by_key[key] = arr
            diagnostics.append({"species": species, "trait": trait, "n_test": len(ids),
                                "n_fits": len(seeds), "n_models": len(models),
                                "n_unique_ids_in_species_union": len(union_ids),
                                "n_missingness_patterns": len(pattern_groups)})
        print(f"Completed {species}: {len(traits)} traits, union IDs={len(union_ids)}, patterns={len(pattern_groups)}", flush=True)

    points = pd.DataFrame(point_rows)
    checks = pd.DataFrame(source_check_rows)
    if checks.abs_difference.max() > 1e-8:
        raise ValueError(f"Point estimates do not reproduce archive: max diff {checks.abs_difference.max()}")

    keys = [(r.species, r.trait, r.contrast) for r in points.itertuples()]
    boot = np.column_stack([boot_by_key[k] for k in keys])
    theta = points.estimate.to_numpy(dtype=float)
    se = boot.std(axis=0, ddof=1)
    if not np.isfinite(boot).all() or np.any(se <= 0):
        raise ValueError("Invalid bootstrap values or zero bootstrap SE")
    tstar = (boot - theta[None, :]) / se[None, :]
    max_abs_t = np.max(np.abs(tstar), axis=1)
    q95 = float(np.quantile(max_abs_t, 0.95, method="linear"))
    lower = theta - q95 * se
    upper = theta + q95 * se
    t_obs = np.abs(theta / se)
    p_adj = (1 + (max_abs_t[:, None] >= t_obs[None, :]).sum(axis=0)) / (B + 1)
    p_unadj_two_sided_boot = (1 + (np.abs(tstar) >= t_obs[None, :]).sum(axis=0)) / (B + 1)

    result = points.copy()
    result["bootstrap_SE"] = se
    result["maxT_critical_95"] = q95
    result["simultaneous_95CI_low"] = lower
    result["simultaneous_95CI_high"] = upper
    result["maxT_FWER_adjusted_p_two_sided"] = p_adj
    result["bootstrap_unadjusted_p_two_sided"] = p_unadj_two_sided_boot
    result["simultaneous_CI_excludes_zero"] = (lower > 0) | (upper < 0)
    result["positive_increment_supported"] = lower > 0
    result["Bonferroni_adjusted_p_diagnostic"] = np.minimum(1.0, p_unadj_two_sided * len(keys))

    # Marginal percentile intervals from the same joint bootstrap for diagnostic comparison.
    qlo, qhi = np.quantile(boot, [0.025, 0.975], axis=0, method="linear")
    result["joint_bootstrap_marginal_95CI_low"] = qlo
    result["joint_bootstrap_marginal_95CI_high"] = qhi

    # Merge archived unadjusted percentile CIs for direct audit.
    old_rows=[]
    for row in result.itertuples():
        path, models = SOURCES[row.species]
        _, _, fixed = read_archive(path)
        metric = "delta_AD-A" if row.contrast.startswith("Dominance") else ("delta_ADE-AD" if models[-1] == "ADE" else "delta_AE-A")
        old = fixed[(fixed.trait == row.trait) & (fixed.scheme == "individual_reference") & (fixed.metric == metric)].iloc[0]
        old_rows.append({"archived_unadjusted_CI_low":float(old.CI_low),"archived_unadjusted_CI_high":float(old.CI_high),
                         "archived_n_boot":int(old.n_boot_valid)})
    result = pd.concat([result.reset_index(drop=True),pd.DataFrame(old_rows)],axis=1)

    result.to_csv(outdir/"joint_maxT_33_contrasts.csv",index=False)
    checks.to_csv(outdir/"point_estimate_reproduction_check.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(outdir/"bootstrap_design_diagnostics.csv",index=False)
    pd.DataFrame({"replicate":np.arange(1,B+1),"max_abs_studentized_deviation":max_abs_t}).to_csv(outdir/"maxT_bootstrap_distribution.csv",index=False)
    meta={"method":"joint, two-sided studentized max-T individual bootstrap",
          "family_size":len(keys),"replicates":B,"random_seed":args.seed,
          "maxT_critical_95":q95,"familywise_alpha":0.05,
          "resampling":"within species, stratified by trait-observation pattern; fixed stratum sizes; common individual resamples across traits/models/fits; species resampled independently",
          "estimand":"mean paired test-set PCC increment across 20 matched fitted models per trait",
          "scope":"conditional on fitted models; retrospective frozen test sets; individual-level sampling reference",
          "notes":["No model refitting was performed.","The 33-member family comprises 8 pig, 20 mussel, and 5 rice component contrasts.","The max-T intervals control family-wise error across all 33 contrasts under the joint bootstrap approximation.","Genomic relatedness remains a separate limitation/sensitivity consideration; these intervals do not establish pedigree-independent validation."]}
    (outdir/"analysis_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("\nPOINT CHECK max abs diff:",checks.abs_difference.max())
    print("FAMILY SIZE",len(keys),"B",B,"q95",q95)
    print("FWER-supported positive increments",int(result.positive_increment_supported.sum()),"/",len(result))
    print(result[["species","trait","contrast","estimate","bootstrap_SE","simultaneous_95CI_low","simultaneous_95CI_high","maxT_FWER_adjusted_p_two_sided","positive_increment_supported"]].to_string(index=False))
    print("OUTPUT",outdir)

if __name__ == "__main__":
    main()
