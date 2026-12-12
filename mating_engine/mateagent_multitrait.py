#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 Multi-trait mate allocation -- the mussel step2 logic, with three corrections
================================================================================

 Single-trait allocation follows the pig pipeline. Multi-trait allocation
 follows the mussel step2 design: a weighted selection index over traits, an
 offspring index mean and standard deviation from simulated gametes, and a
 usefulness criterion that trades expected mean against segregation variance.

 THREE THINGS ARE DELIBERATELY DIFFERENT FROM mussel_step2_A.py
 ------------------------------------------------------------------------------
 1. SMITH-HAZEL IS COMPUTED PROPERLY.
    The original smith_hazel() returned b = a / sd, which ignores the
    covariance between traits entirely. The correct index weights solve
        b = P^-1 G a
    with P the phenotypic covariance, G the genetic covariance and a the
    economic weights. When every genetic correlation is positive -- as in this
    mussel set, where all 38 pairs are non-negative -- ignoring them
    systematically misstates how much the index actually gains. Both versions
    are returned so the size of the difference is visible rather than assumed.

 2. SELECTION INTENSITY IS DERIVED, NOT PASTED.
    i = phi(Phi^-1(1-p)) / p with p = off_per_cross / n_screen. The value 2.665
    in the original corresponds to p = 5/500 = 1%. It is recomputed here from
    whatever the user actually sets, because a hard-coded 2.665 silently
    becomes wrong the moment the screening scale changes.

 3. THE INDEX STANDARD DEVIATION IS COMPUTED ON THE GAMETE INDEX ITSELF.
    The original combined per-trait gamete variances as sum(var_t * b_t^2),
    which drops every cross-trait covariance term. Here each simulated gamete
    is collapsed to a single index value first, and the variance is taken of
    that -- so the covariances are carried exactly, up to simulation error.

 WHAT THE INDEX SD STILL DOES NOT COVER, AND WHY IT IS A LOWER BOUND
 ------------------------------------------------------------------------------
 Traits routed to ADD+DOM or FULL carry non-additive deviations that also vary
 within a full-sib family. Their contribution to within-cross variance is NOT
 included, because the cross-trait covariance of dominance and epistatic
 deviations is not estimated anywhere in this pipeline -- a multi-trait REML on
 additive kernels does not produce it. index_sd is therefore a LOWER BOUND for
 any trait not routed to ADD, and the affected traits are named in the report
 rather than left for the reader to work out.
================================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------- index
def smith_hazel(G0, P0, econ_w, traits):
    """
    Returns (b_correct, b_naive).
      b_correct = P^-1 G a      the actual Smith-Hazel solution
      b_naive   = a / sd_g      what the original code did, kept for contrast
    """
    a = np.array([float(econ_w[t]) for t in traits], float)
    G0 = np.asarray(G0, float)
    P0 = np.asarray(P0, float)
    if G0.shape != P0.shape or G0.shape[0] != len(a):
        raise SystemExit(
            f"index matrices do not match the trait list: G0 {G0.shape}, "
            f"P0 {P0.shape}, {len(a)} traits")
    jitter = 1e-8 * np.trace(P0) / max(len(a), 1)
    b_correct = np.linalg.solve(P0 + jitter * np.eye(len(a)), G0 @ a)
    sd = np.sqrt(np.maximum(np.diag(G0), 1e-12))
    b_naive = a / sd
    return b_correct, b_naive


def selection_intensity(n_screen, off_per_cross):
    """i = phi(Phi^-1(1-p)) / p, p = off_per_cross / n_screen."""
    if n_screen <= 0 or off_per_cross <= 0 or off_per_cross >= n_screen:
        raise SystemExit(
            f"selection intensity undefined for n_screen={n_screen}, "
            f"off_per_cross={off_per_cross}; need 0 < off_per_cross < n_screen")
    p = off_per_cross / n_screen
    return float(norm.pdf(norm.ppf(1 - p)) / p), float(p)


# ---------------------------------------------------------------- gametes
def gamete_index_stats(H, chrom, pos, eff, p_ref, b, n_gam, cm_per_mb, rng,
                       gametes_fn):
    """
    Per individual, the mean and variance of the INDEX value across simulated
    gametes. Collapsing each gamete to one index value before taking the
    variance keeps the cross-trait covariance terms that a per-trait variance
    sum would discard.

    eff is markers x traits; b is the index weight vector over those traits.
    """
    n = H.shape[0]
    mean = np.empty(n)
    var = np.empty(n)
    w = eff @ b                       # marker effects already collapsed onto
    off = 2.0 * (p_ref @ w)           # the index scale
    for k in range(n):
        gam = gametes_fn(H[k], chrom, pos, n_gam, rng, cm_per_mb)
        v = 2.0 * (gam @ w) - off     # diploid scale, centred on the panel
        mean[k] = v.mean()
        var[k] = v.var()
    return mean, var


# ---------------------------------------------------------------- allocation
def pareto_front(P):
    """Non-dominated mask, maximising every column."""
    nd = np.ones(len(P), bool)
    for a in np.argsort(-P.sum(axis=1)):
        if not nd[a]:
            continue
        nd[np.all(P <= P[a], axis=1) & np.any(P < P[a], axis=1)] = False
        nd[a] = True
    return nd


def pick_under_constraints(score, sire_idx, dam_idx, inbreeding,
                           n_parents, max_use, f_cap, n_recommend):
    use = np.zeros(n_parents, int)
    chosen = []
    for k in np.argsort(-score):
        if inbreeding[k] > f_cap:
            continue
        s, d = sire_idx[k], dam_idx[k]
        if use[s] >= max_use or use[d] >= max_use:
            continue
        chosen.append(k)
        use[s] += 1
        use[d] += 1
        if len(chosen) >= n_recommend:
            break
    return np.asarray(chosen, int), use


def constraint_diagnosis(use, chosen, max_use):
    """
    Whether the plan was decided by the criterion or by the cap.

    When the median use of the parents that were actually used equals the cap,
    the constraint is binding on the typical parent, and the ranking criterion
    is no longer what distinguishes the plan. This came out of the EHVI
    comparison, where the apparent diversity advantage of one criterion
    disappeared once the cap was recognised as the thing doing the work:
    lowering the cap achieves the same diversity without changing criterion.
    """
    used = use[use > 0]
    if len(used) == 0:
        return dict(binding=False, median_use=0.0, note="no parent used")
    med = float(np.median(used))
    binding = med >= max_use
    return dict(
        binding=bool(binding), median_use=med, max_use=int(max_use),
        n_parents_used=int(len(used)),
        note=("the cap is binding on the median parent, so the plan is being "
              "shaped by the use constraint rather than by the ranking "
              "criterion. If the goal is more diverse parentage, lower the cap "
              "-- do not switch criterion." if binding else
              "the cap is not binding on the median parent; the ranking "
              "criterion is what distinguishes the plan."))


def allocate_multitrait(cross_values, gam_mean, gam_var, sire_idx, dam_idx,
                        ids, inbreeding, b, traits, key_traits, cfg,
                        lower_bound_traits):
    """
    cross_values : n_cross x n_trait, the predicted cross mean for each trait,
                   each computed under that trait's own chosen model
    gam_mean/var : per-parent index mean and variance from simulated gametes
    """
    i_int, p_sel = selection_intensity(cfg["n_screen"], cfg["off_per_cross"])
    idx_mean = cross_values @ b
    idx_var = gam_var[sire_idx] + gam_var[dam_idx]
    idx_sd = np.sqrt(np.maximum(idx_var, 0.0))
    usefulness = idx_mean + i_int * idx_sd

    df = pd.DataFrame(dict(
        sire=ids[sire_idx], dam=ids[dam_idx],
        index_mean=idx_mean, index_sd=idx_sd, usefulness=usefulness,
        progeny_inbreeding=inbreeding))
    for j, t in enumerate(traits):
        df[f"{t}_cross_mean"] = cross_values[:, j]

    kidx = [traits.index(t) for t in key_traits]
    df["pareto_optimal"] = pareto_front(cross_values[:, kidx])

    plans = {}
    for name, score in (("usefulness", usefulness), ("mean", idx_mean)):
        sel, use = pick_under_constraints(
            score, sire_idx, dam_idx, inbreeding, len(ids),
            cfg["max_use_per_parent"], cfg["inbreed_cap"], cfg["n_recommend"])
        plans[name] = dict(rows=sel, diagnosis=constraint_diagnosis(
            use, sel, cfg["max_use_per_parent"]))

    meta = dict(
        selection_intensity=i_int, selected_proportion=p_sel,
        n_screen=cfg["n_screen"], off_per_cross=cfg["off_per_cross"],
        index_sd_is_lower_bound=bool(lower_bound_traits),
        lower_bound_traits=list(lower_bound_traits),
        note=("index_sd omits the within-family variance contributed by "
              "non-additive deviations for the traits listed, because the "
              "cross-trait covariance of those deviations is not estimated. "
              "Usefulness for crosses involving them is therefore "
              "conservative." if lower_bound_traits else
              "every trait is allocated on additive effects only, so index_sd "
              "is complete rather than a lower bound."))
    return df, plans, meta
