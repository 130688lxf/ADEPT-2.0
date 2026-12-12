#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""See the ADEPT English documentation for method and usage details."""
from __future__ import annotations

import os
from itertools import combinations

import numpy as np
import pandas as pd

import pig_epistasis_pipeline as Q


def _greedy(df, score, n_crosses, max_use, f_max):
    order = np.argsort(-score)
    use, chosen = {}, []
    F = df.progeny_F.values; S = df.sire.values; D = df.dam.values
    for k in order:
        if F[k] > f_max:
            continue
        if use.get(S[k], 0) >= max_use or use.get(D[k], 0) >= max_use:
            continue
        use[S[k]] = use.get(S[k], 0) + 1; use[D[k]] = use.get(D[k], 0) + 1
        chosen.append(k)
        if len(chosen) >= n_crosses:
            break
    return chosen


def _plan(df, idx, name):
    p = df.iloc[idx].copy(); p.insert(0, "strategy", name)
    return p


def run_strategies(a, X, y, chrom, pos, snp_names, Ha, Hd, Xc, Kfull, meta,
                   agg, sel, out_dir):
    n, m = X.shape
    mu = X.mean(0)
    Xfix = np.ones((n, 1))
    has_epi = len(sel) > 0

    if has_epi:
        KT = Q.pairs_kernel(sel, sel[0][3], X, Ha, Hd, Xc)
        K = {k: Kfull[k] for k in ("A", "D")}; K["TOP"] = KT
        keys = ["A", "D", "TOP"]
    else:
        K = {k: Kfull[k] for k in ("A", "D")}
        keys = ["A", "D"]
    mm, alpha, var = Q.offspring_components(a, X, Ha, Hd, chrom, K, meta,
                                            y, Xfix, keys)
    tot = sum(v for k, v in var.items() if k != "_resid") + var["_resid"]
    var_frac = {k: var[k] / tot for k in keys}

    a_hat = var["A"] * (Ha.T @ alpha) / (meta["sA"] * (
        2 * np.sum((mu / 2) * (1 - mu / 2)) + 1e-12))
    d_hat = (var["D"] * (Hd.T @ alpha) / (meta["sD"] * (
        np.sum(np.var(Hd, 0)) + 1e-12)) if "D" in var else np.zeros(m))
    if has_epi:
        pair_idx = [(i, j) for _, i, j, _ in sel]
        feat_mean = np.array([(Ha[:, i] * Ha[:, j]).mean() for i, j in pair_idx])
        feat_std = np.array([(Ha[:, i] * Ha[:, j]).std() for i, j in pair_idx])
        feat_std[feat_std < 1e-10] = 1.0
        Z = np.column_stack([Q.pair_feature(tg, tg, X, Ha, Hd, Xc, i, j)
                             for (_, i, j, tg) in sel])
        top_eff = var["TOP"] * (Z.T @ alpha) / (Z.shape[1] + 1e-12)
        ai = np.array([p[0] for p in pair_idx]); aj = np.array([p[1] for p in pair_idx])

    rng = np.random.default_rng(a.seed)
    cand = np.sort(rng.choice(n, min(a.n_candidates, n), replace=False))
    nc = len(cand)
    p_aa = np.mean(X == 1, axis=0)
    var_A = np.var(Ha, axis=0)
    beta_d = np.where(var_A > 1e-12, (p_aa * (1 - mu)) / np.maximum(var_A, 1e-12), 0.0)

    pairs = list(combinations(range(nc), 2)); npair = len(pairs)
    ii = np.array([p[0] for p in pairs]); jj = np.array([p[1] for p in pairs])
    add = np.empty(npair); dom = np.empty(npair); epi = np.zeros(npair)
    inb = np.empty(npair); het = np.empty(npair)
    CH = 2000
    for s in range(0, npair, CH):
        e = min(s + CH, npair)
        a_ = X[cand][ii[s:e]] / 2.0; b_ = X[cand][jj[s:e]] / 2.0
        e_ha = (a_ + b_) - mu[None, :]
        p_het = a_ * (1 - b_) + (1 - a_) * b_
        e_hd = p_het - p_aa[None, :] - beta_d[None, :] * e_ha
        add[s:e] = e_ha @ a_hat
        dom[s:e] = e_hd @ d_hat
        het[s:e] = p_het.mean(1)
        if has_epi and sel[0][3] == "MULT":
            feat = e_ha[:, ai] * e_ha[:, aj]
            feat = (feat - feat_mean[None, :]) / feat_std[None, :]
            epi[s:e] = feat @ top_eff
        inb[s:e] = meta["KA_raw"][cand[ii[s:e]], cand[jj[s:e]]] / 2.0

    df = pd.DataFrame(dict(
        sire=cand[ii], dam=cand[jj], gv_add=add, gv_dom=dom, gv_epi=epi,
        gv_nonadd=dom + epi, gv_add_dom=add + dom, gv_full=add + dom + epi,
        progeny_F=inb, exp_heterozygosity=het))
    df.to_csv(os.path.join(out_dir, f"{a.trait}_all_crosses.csv"), index=False)

    plans = {}
    plans["ADD"] = _plan(df, _greedy(df, df.gv_add.values, a.n_crosses,
                                     a.max_use, a.f_max), "ADD")
    if not has_epi:
        summ = pd.DataFrame([dict(
            trait=a.trait, strategy="ADD", n_crosses=len(plans["ADD"]),
            n_pairs_used=0, mean_gv_add=float(plans["ADD"].gv_add.mean()),
            mean_gv_full=float(plans["ADD"].gv_full.mean()),
            add_retained_vs_ADD=1.0, overlap_with_ADD=1.0, crosses_changed=0,
            epi_var_frac=0.0)])
        summ.to_csv(os.path.join(out_dir, f"{a.trait}_strategy_summary.csv"),
                    index=False)
        pd.concat(plans.values(), ignore_index=True).to_csv(
            os.path.join(out_dir, f"{a.trait}_mating_plan.csv"), index=False)
        return summ

    plans["ADD+DOM"] = _plan(df, _greedy(df, df.gv_add_dom.values, a.n_crosses,
                                         a.max_use, a.f_max), "ADD+DOM")
    plans["FULL_naive"] = _plan(df, _greedy(df, df.gv_full.values, a.n_crosses,
                                            a.max_use, a.f_max), "FULL_naive")
    # two_stage
    thr = np.quantile(df.gv_add.values, a.add_quantile)
    elig = df[df.gv_add >= thr].copy()
    idx_sub = _greedy(elig.reset_index(drop=True), elig.gv_nonadd.values,
                      a.n_crosses, a.max_use, a.f_max)
    gsel = elig.index.values[idx_sub]
    plans["two_stage"] = _plan(df, [df.index.get_loc(g) for g in gsel],
                               "two_stage")
    # weighted
    w_d = var_frac["D"] / max(var_frac["A"], 1e-9)
    w_e = var_frac["TOP"] / max(var_frac["A"], 1e-9)
    score = df.gv_add.values + w_d * df.gv_dom.values + w_e * df.gv_epi.values
    plans["weighted"] = _plan(df, _greedy(df, score, a.n_crosses, a.max_use,
                                          a.f_max), "weighted")
    # add_floor
    floor = np.quantile(plans["ADD"].gv_add.values, a.floor_quantile)
    sub = df[df.gv_add.values >= floor].copy()
    idx_sub = _greedy(sub.reset_index(drop=True), sub.gv_full.values,
                      a.n_crosses, a.max_use, a.f_max)
    gsel = sub.index.values[idx_sub]
    plans["add_floor"] = _plan(df, [df.index.get_loc(g) for g in gsel],
                               "add_floor")

    pd.concat(plans.values(), ignore_index=True).to_csv(
        os.path.join(out_dir, f"{a.trait}_mating_plan.csv"), index=False)

    base = set(zip(plans["ADD"].sire, plans["ADD"].dam))
    add_ADD = plans["ADD"].gv_add.mean()
    rows = []
    for name, p in plans.items():
        s = set(zip(p.sire, p.dam))
        rows.append(dict(
            trait=a.trait, strategy=name, n_crosses=len(p),
            n_pairs_used=len(sel), epi_var_frac=var_frac.get("TOP", 0.0),
            mean_gv_add=float(p.gv_add.mean()),
            mean_gv_dom=float(p.gv_dom.mean()),
            mean_gv_epi=float(p.gv_epi.mean()),
            mean_gv_full=float(p.gv_full.mean()),
            add_retained_vs_ADD=float(p.gv_add.mean() / add_ADD),
            mean_F=float(p.progeny_F.mean()),
            overlap_with_ADD=len(s & base) / max(len(base), 1),
            crosses_changed=len(base) - len(s & base)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, f"{a.trait}_strategy_summary.csv"),
                index=False)
    return summ
