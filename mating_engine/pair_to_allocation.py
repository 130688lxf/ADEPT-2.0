#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""See the ADEPT English documentation for method and usage details."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pig_epik_pipeline_v6 as P
import pig_epistasis_pipeline as Q


def say(*a):
    print(*a, flush=True)


# ---- per-worker shared state (loaded once per process) --------------------
_W = {}


def _worker_init(bfile, first_trait, n_threads):
    """See the ADEPT English documentation for method and usage details."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n_threads)
    import numpy as _np
    import pig_epik_pipeline_v6 as _P
    import pig_epistasis_pipeline as _Q
    pc = _P.CFG()
    pc.BFILE, pc.N_PCS = bfile, 0
    pc.PHENO_FILE, pc.TRAIT = f"{first_trait}.phe", first_trait
    pc.COV_FILE = pc.QCOV_FILE = None
    X, _, chrom, pos, snp_names, _ = _P.load_real(pc)
    Ha, Hd = _P.noia(X)
    Xx = (X > 0).astype(_np.float64) * 2 - 1
    xc = Xx - Xx.mean(0); sd = xc.std(0); sd[sd < 1e-12] = 1.0
    Xc = xc / sd
    qc = _Q.CFG(); qc.CACHE_DIR = "pig_kernel_cache"; qc.DO_CIS = False
    Kbig, meta = _Q.build_kernels(qc, X, Ha, Hd, chrom, keep_xc=False)
    _W.update(X=X, chrom=chrom, pos=pos, snp_names=snp_names,
              Ha=Ha, Hd=Hd, Xc=Xc, K_AD={k: Kbig[k] for k in ("A", "D")},
              meta=meta, bfile=bfile, n=X.shape[0])
    say(f"[worker {os.getpid()}] initialized (n={X.shape[0]}, "
        f"BLAS threads={n_threads})")


def _worker_trait(args):
    """See the ADEPT English documentation for method and usage details."""
    (trait, summary_records, typ, min_d_floor, min_nominated,
     cfg_dict, out) = args
    import pandas as _pd
    import pig_epik_pipeline_v6 as _P
    td = os.path.join(out, trait)
    os.makedirs(td, exist_ok=True)
    status_p = os.path.join(td, "STATUS.json")
    if os.path.exists(status_p):
        st = json.load(open(status_p))
        if st.get("done"):
            return trait, dict(skipped=True, **st)

    class CFG:
        SEED = cfg_dict["seed"]; N_CANDIDATES = cfg_dict["n_candidates"]
        N_CROSSES = cfg_dict["n_crosses"]; MAX_USE = cfg_dict["max_use"]
        F_MAX = cfg_dict["f_max"]
    cfg = CFG()
    summary = _pd.DataFrame(summary_records)
    try:
        pc = _P.CFG()
        pc.BFILE, pc.N_PCS = _W["bfile"], 0
        pc.PHENO_FILE, pc.TRAIT = f"{trait}.phe", trait
        pc.COV_FILE = pc.QCOV_FILE = None
        Xt, y, _, _, _, _ = _P.load_real(pc)
        if Xt.shape[0] != _W["n"]:
            jdump(dict(done=False, skipped=True,
                       reason=f"phenotype sample count {Xt.shape[0]} != kernel construction {_W['n']}, "
                              f"requires a separate run"), status_p)
            return trait, dict(skipped=True, reason='Individual counts do not match')

        sel, info = select_pairs(summary, trait, typ, min_d_floor,
                                 min_nominated)
        jdump(info, os.path.join(td, "pool_size_decision.json"))
        _pd.DataFrame(info["passed_pairs"]).to_csv(
            os.path.join(td, "selected_pairs_for_allocation.csv"), index=False)

        if not sel:
            jdump(dict(done=True, n_pairs_passed=0,
                       note='No validated epistatic pairs; falling back to additive-only allocation'), status_p)
            _pd.DataFrame([dict(trait=trait, strategy="ADD_only",
                                n_pairs_used=0, epi_var_frac=0.0,
                                overlap_with_ADD=1.0, crosses_changed=0)]
                          ).to_csv(os.path.join(td, "_row.csv"), index=False)
            return trait, dict(done=True, n_pairs_passed=0)

        sel_names = [(p["snp_i"], p["snp_j"]) for p in info["passed_pairs"]]
        summ, var_frac = run_allocation(
            trait, sel_names, typ, _W["X"], y, _W["chrom"], _W["pos"],
            _W["snp_names"], _W["Ha"], _W["Hd"], _W["Xc"], _W["K_AD"],
            _W["meta"], cfg, td)
        summ.to_csv(os.path.join(td, "_row.csv"), index=False)
        full = summ[summ.strategy == "FULL"].iloc[0]
        jdump(dict(done=True, n_pairs_passed=len(sel),
                   epi_var_frac=var_frac["TOP"],
                   crosses_changed=int(full.crosses_changed)), status_p)
        return trait, dict(done=True, n_pairs_passed=len(sel),
                           crosses_changed=int(full.crosses_changed),
                           epi_var_frac=float(var_frac["TOP"]))
    except Exception as e:
        jdump(dict(done=False, error=str(e),
                   traceback=traceback.format_exc()), status_p)
        return trait, dict(error=str(e))


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def select_pairs(summary, trait, typ, min_d_floor, min_nominated):
    """See the ADEPT English documentation for method and usage details."""
    g = summary[(summary.trait == trait) & (summary.type == typ)].copy()
    if g.empty:
        return [], dict(reason='No record for this trait/type in pair_summary',
                        n_candidates_pairs=0)
    passed = g[(g.all_folds) & (g.min_d > min_d_floor)]
    if min_nominated > 0 and "n_folds_nominated" in passed:
        passed = passed[passed.n_folds_nominated >= min_nominated]
    passed = passed.sort_values("mean_d", ascending=False)

    
    
    if len(passed):
        min_nom = int(passed.n_folds_nominated.min()) if \
            "n_folds_nominated" in passed else 5
        
        if min_nom >= 4:               
            suggested_k = 15
        elif min_nom >= 3:
            suggested_k = 20
        else:
            suggested_k = 30
    else:
        suggested_k = 30

    sel = [(float(r.mean_d), r.snp_i, r.snp_j, typ)
           for r in passed.itertuples()]
    info = dict(
        n_pairs_total=int(len(g)),
        n_pairs_all_folds=int(g.all_folds.sum()),
        n_pairs_passed=int(len(passed)),
        min_d_floor=min_d_floor, min_nominated=min_nominated,
        suggested_next_scan_top_k=suggested_k,
        passed_pairs=[dict(snp_i=r.snp_i, snp_j=r.snp_j,
                           mean_d=float(r.mean_d), min_d=float(r.min_d),
                           n_folds_improved=int(r.n_folds_improved),
                           n_folds_nominated=int(getattr(r, "n_folds_nominated", -1)))
                      for r in passed.itertuples()])
    return sel, info


def run_allocation(trait, sel_names, typ, X, y, chrom, pos, snp_names,
                   Ha, Hd, Xc, K_AD, meta, cfg, out_dir):
    """See the ADEPT English documentation for method and usage details."""
    n, m = X.shape
    name_to_idx = {s: k for k, s in enumerate(snp_names)}
    sel = []
    for si, sj in sel_names:
        if si in name_to_idx and sj in name_to_idx:
            sel.append((1.0, name_to_idx[si], name_to_idx[sj], typ))
    if not sel:
        raise RuntimeError('Validated SNP pair was not found in the marker set')

    KT = Q.pairs_kernel(sel, typ, X, Ha, Hd, Xc)
    if KT is None:
        raise RuntimeError('Could not construct the pair kernel because all interaction features are constant')
    K = dict(K_AD); K["TOP"] = KT
    Xfix = np.ones((n, 1))
    keys = ["A", "D", "TOP"]
    mm, alpha, var = Q.offspring_components(cfg, X, Ha, Hd, chrom, K, meta,
                                            y, Xfix, keys)
    tot = sum(v for k, v in var.items() if k != "_resid") + var["_resid"]
    var_frac = {k: var[k] / tot for k in keys}
    jdump(dict(variance_fraction=var_frac, resid=var["_resid"] / tot),
          os.path.join(out_dir, "variance_components.json"))

    mu = X.mean(0)
    a_hat = var["A"] * (Ha.T @ alpha) / (meta["sA"] * (
        2 * np.sum((mu / 2) * (1 - mu / 2)) + 1e-12))
    d_hat = (var["D"] * (Hd.T @ alpha) / (meta["sD"] * (
        np.sum(np.var(Hd, 0)) + 1e-12)) if "D" in var else np.zeros(m))

    pair_idx = [(i, j) for _, i, j, _ in sel]
    feat_mean = np.array([(Ha[:, i] * Ha[:, j]).mean() for i, j in pair_idx])
    feat_std = np.array([(Ha[:, i] * Ha[:, j]).std() for i, j in pair_idx])
    feat_std[feat_std < 1e-10] = 1.0
    Zcols = [Q.pair_feature(typ, tg, X, Ha, Hd, Xc, i, j)
             for (_, i, j, tg) in sel]
    Z = np.column_stack([c for c in Zcols if c is not None])
    top_eff = var["TOP"] * (Z.T @ alpha) / (Z.shape[1] + 1e-12)

    rng = np.random.default_rng(cfg.SEED)
    cand = np.sort(rng.choice(n, min(cfg.N_CANDIDATES, n), replace=False))
    nc = len(cand)
    p_aa = np.mean(X == 1, axis=0)
    var_A = np.var(Ha, axis=0)
    beta_d = np.where(var_A > 1e-12, (p_aa * (1 - mu)) / np.maximum(var_A, 1e-12), 0.0)

    pairs = list(combinations(range(nc), 2))
    npair = len(pairs)
    ii = np.array([p[0] for p in pairs]); jj = np.array([p[1] for p in pairs])
    add = np.empty(npair); dom = np.empty(npair); epi = np.zeros(npair)
    inb = np.empty(npair); het = np.empty(npair)
    ai = np.array([p[0] for p in pair_idx]); aj = np.array([p[1] for p in pair_idx])

    CH = 2000
    for s in range(0, npair, CH):
        e = min(s + CH, npair)
        a_ = X[cand][ii[s:e]] / 2.0
        b_ = X[cand][jj[s:e]] / 2.0
        e_ha_full = (a_ + b_) - mu[None, :]
        p_het = a_ * (1 - b_) + (1 - a_) * b_
        e_hd = p_het - p_aa[None, :] - beta_d[None, :] * e_ha_full
        add[s:e] = e_ha_full @ a_hat
        dom[s:e] = e_hd @ d_hat
        het[s:e] = p_het.mean(1)
        if typ == "MULT":
            feat = e_ha_full[:, ai] * e_ha_full[:, aj]
            feat = (feat - feat_mean[None, :]) / feat_std[None, :]
            epi[s:e] = feat @ top_eff
        inb[s:e] = meta["KA_raw"][cand[ii[s:e]], cand[jj[s:e]]] / 2.0

    df = pd.DataFrame(dict(
        sire=cand[ii], dam=cand[jj], gv_add=add, gv_dom=dom, gv_epi=epi,
        gv_add_dom=add + dom, gv_full=add + dom + epi,
        progeny_F=inb, exp_heterozygosity=het))
    df.to_csv(os.path.join(out_dir, f"{trait}_all_crosses.csv"), index=False)

    plans = {}
    for strat, col in [("ADD", "gv_add"), ("ADD+DOM", "gv_add_dom"),
                       ("FULL", "gv_full")]:
        order = np.argsort(-df[col].values)
        use, chosen = {}, []
        for k in order:
            if df.progeny_F.values[k] > cfg.F_MAX:
                continue
            s_, d_ = df.sire.values[k], df.dam.values[k]
            if use.get(s_, 0) >= cfg.MAX_USE or use.get(d_, 0) >= cfg.MAX_USE:
                continue
            use[s_] = use.get(s_, 0) + 1; use[d_] = use.get(d_, 0) + 1
            chosen.append(k)
            if len(chosen) >= cfg.N_CROSSES:
                break
        plans[strat] = df.iloc[chosen].copy()
        plans[strat].insert(0, "strategy", strat)
    pd.concat(plans.values(), ignore_index=True).to_csv(
        os.path.join(out_dir, f"{trait}_mating_plan.csv"), index=False)

    base = set(zip(plans["ADD"].sire, plans["ADD"].dam))
    rows = []
    for strat, p in plans.items():
        s = set(zip(p.sire, p.dam))
        rows.append(dict(trait=trait, strategy=strat, n_crosses=len(p),
                         n_pairs_used=len(sel),
                         epi_var_frac=var_frac["TOP"],
                         mean_gv_full=float(p.gv_full.mean()),
                         mean_gv_epi=float(p.gv_epi.mean()),
                         mean_F=float(p.progeny_F.mean()),
                         overlap_with_ADD=len(s & base) / max(len(base), 1),
                         crosses_changed=len(base) - len(s & base)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, f"{trait}_plan_summary.csv"), index=False)
    return summ, var_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfile", default="duroc_final_pruned_w500")
    ap.add_argument("--perfold_dir", required=True,
                    help='Directory containing pair_summary.csv (output from focal_pair_perfold)')
    ap.add_argument("--perfold_csv", default="pair_summary.csv")
    ap.add_argument("--traits", nargs="+", required=True)
    ap.add_argument("--type", default="MULT")
    ap.add_argument("--min_d_floor", type=float, default=0.0,
                    help='Minimum required worst-fold increment (default 0; the worst fold must also be positive)')
    ap.add_argument("--min_nominated", type=int, default=0,
                    help='Optionally require nomination in at least this many top-K folds')
    ap.add_argument("--n_candidates", type=int, default=100)
    ap.add_argument("--n_crosses", type=int, default=50)
    ap.add_argument("--max_use", type=int, default=4)
    ap.add_argument("--f_max", type=float, default=0.10)
    ap.add_argument("--out", default="allocation_all")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--jobs", type=int, default=1,
                    help='Number of traits processed in parallel (workers). Six workers are suggested on a 24-core server.')
    ap.add_argument("--threads_per_job", type=int, default=4,
                    help='BLAS threads per worker; jobs multiplied by threads_per_job should not exceed available CPU cores'
                         " (6*4=24) .")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sfile = os.path.join(a.perfold_dir, a.perfold_csv)
    if not os.path.exists(sfile):
        raise SystemExit(f"not found {sfile}")
    summary = pd.read_csv(sfile)
    say(f"[perfold] loaded {len(summary)} rows; traits covered "
        f"{sorted(summary.trait.unique())}")

    all_summary_path = os.path.join(a.out, "_ALL_TRAITS_SUMMARY.csv")
    summary_records = summary.to_dict("records")
    cfg_dict = dict(seed=a.seed, n_candidates=a.n_candidates,
                    n_crosses=a.n_crosses, max_use=a.max_use, f_max=a.f_max)
    jobs = [(t, summary_records, a.type, a.min_d_floor, a.min_nominated,
             cfg_dict, a.out) for t in a.traits]

    if a.jobs <= 1:
        
        _worker_init(a.bfile, a.traits[0], a.threads_per_job)
        for j in jobs:
            trait = j[0]
            say(f"\n{'='*70}\ntraits {trait}\n{'='*70}")
            t, res = _worker_trait(j)
            say(f"  {t}: {res}")
    else:
        say(f"\n[parallel] {a.jobs} processes x threads per process {a.threads_per_job} BLAS threads "
            f"= {a.jobs*a.threads_per_job} CPU cores")
        with ProcessPoolExecutor(
                max_workers=a.jobs,
                initializer=_worker_init,
                initargs=(a.bfile, a.traits[0], a.threads_per_job)) as ex:
            futs = {ex.submit(_worker_trait, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                trait = futs[fut]
                try:
                    t, res = fut.result()
                    say(f"[completed] {t}: {res}")
                except Exception as e:
                    say(f"[worker error] {trait}: {e}")

    
    parts=[]
    for trait in a.traits:
        rp=os.path.join(a.out, trait, "_row.csv")
        if os.path.exists(rp):
            parts.append(pd.read_csv(rp))
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(all_summary_path, index=False)

    say("\n" + "=" * 70)
    if os.path.exists(all_summary_path):
        A = pd.read_csv(all_summary_path)
        full = A[A.strategy == "FULL"] if "FULL" in A.strategy.values else A
        say('Cross-trait summary (FULL strategy):')
        cols = [c for c in ["trait", "n_pairs_used", "epi_var_frac",
                            "overlap_with_ADD", "crosses_changed"]
                if c in full.columns]
        say(full[cols].round(4).to_string(index=False))
    say(f"\n-> {a.out}/_ALL_TRAITS_SUMMARY.csv and trait subdirectories")


if __name__ == "__main__":
    main()
