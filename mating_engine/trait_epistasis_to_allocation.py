#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""See the ADEPT English documentation for method and usage details."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd


def say(*a):
    print(*a, flush=True)


def jdump(o, p):
    with open(p, "w") as f:
        json.dump(o, f, indent=2, default=str)


# ----- per-worker shared state for the validation step ---------------------




#





_V = {}


def _set_threads(n_threads):
    """See the ADEPT English documentation for method and usage details."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n_threads)


def _val_cell(task):
    """See the ADEPT English documentation for method and usage details."""
    i, j, tag, seed = task
    Q = _V["Q"]
    if seed not in _V["base"]:
        return None
    accA, ya, tr, te = _V["base"][seed]
    KT = Q.pairs_kernel([(1.0, i, j, tag)], tag, _V["X"], _V["Ha"], _V["Hd"],
                        _V["Xc"])
    if KT is None:
        return None
    Kl = dict(_V["K"]); Kl["TOP"] = KT
    g1, _, _ = Q.fit_gebv(_V["y"], _V["Xfix"], Kl,
                          ["A", "D", _V["agg"], "TOP"], tr, te)
    if g1 is None:
        return None
    return dict(snp_i=_V["snp_names"][i], snp_j=_V["snp_names"][j],
                chr_i=int(_V["chrom"][i]), chr_j=int(_V["chrom"][j]),
                pos_i=int(_V["pos"][i]), pos_j=int(_V["pos"][j]),
                seed=seed, tag=tag, acc_agg=accA,
                acc_with_pair=Q.pcc(ya, g1),
                d_vs_AGG=Q.pcc(ya, g1) - accA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfile", default="duroc_final_pruned_w500")
    ap.add_argument("--trait", required=True)
    ap.add_argument("--pheno")
    ap.add_argument("--types", nargs="+", default=["MULT"])
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--threads_per_job", type=int, default=4)
    ap.add_argument("--reuse_scores", default=None,
                    help='Existing score-pool directory (containing <trait>_pool_seed*.json) to reuse')
    # allocation
    ap.add_argument("--n_candidates", type=int, default=100)
    ap.add_argument("--n_crosses", type=int, default=50)
    ap.add_argument("--max_use", type=int, default=4)
    ap.add_argument("--f_max", type=float, default=0.10)
    ap.add_argument("--add_quantile", type=float, default=0.70)
    ap.add_argument("--floor_quantile", type=float, default=0.80)
    ap.add_argument("--out", default="pipe")
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "_scores"); os.makedirs(ck, exist_ok=True)
    status_p = os.path.join(a.out, "STATUS.json")
    pheno = a.pheno or f"{a.trait}.phe"
    if not os.path.exists(pheno):
        raise SystemExit(f"Phenotype file not found {pheno}")

    import pig_epik_pipeline_v6 as P
    import pig_epistasis_pipeline as Q

    
    pc = P.CFG(); pc.BFILE, pc.N_PCS = a.bfile, 0
    pc.PHENO_FILE, pc.TRAIT = pheno, a.trait
    pc.COV_FILE = pc.QCOV_FILE = None
    X, y, chrom, pos, snp_names, _ = P.load_real(pc)
    n, m = X.shape
    say(f"[data] {n} x {m}  trait={a.trait}")
    Ha, Hd = P.noia(X)
    Xx = (X > 0).astype(np.float64) * 2 - 1
    xc = Xx - Xx.mean(0); sd = xc.std(0); sd[sd < 1e-12] = 1.0
    Xc = xc / sd; del Xx, xc
    qc = Q.CFG(); qc.CACHE_DIR = "pig_kernel_cache"; qc.DO_CIS = False
    K, meta = Q.build_kernels(qc, X, Ha, Hd, chrom, keep_xc=False)
    labels, _ = P.structure_clusters(K["A"], None, 10, a.seed)
    agg = "MULT_t" if "MULT_t" in K else "HAD"
    cfg = Q.CFG()
    name_to_idx = {s: k for k, s in enumerate(snp_names)}

    
    folds, pools = [], {}
    for s in range(a.folds):
        seed = a.seed + s * 101
        tr, te = Q.make_split(n, labels, cfg.SPLIT, cfg.TEST_FRAC, seed)
        folds.append((seed, tr, te))
        fn = f"{a.trait}_pool_seed{seed}_k{a.top_k}.json"
        
        src = None
        for d in ([a.reuse_scores] if a.reuse_scores else []) + [ck]:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                src = p; break
            
            p2 = os.path.join(d, f"{a.trait}_pool_seed{seed}.json")
            if os.path.exists(p2):
                src = p2; break
        if src:
            pools[seed] = {t: [tuple(x) for x in v]
                           for t, v in json.load(open(src)).items()}
            say(f"  [1] fold {s+1}: reusing score cache {src}")
            continue
        t0 = time.time()
        tops = Q.score_genomewide(X[tr], y[tr], tuple(a.types), a.top_k,
                                  cfg.SCAN_CHUNK, cfg.MIN_CELL, verbose=(s == 0))
        pools[seed] = tops
        json.dump({t: [list(x) for x in v] for t, v in tops.items()},
                  open(os.path.join(ck, fn), "w"))
        say(f"  [1] fold {s+1}: scoring {time.time()-t0:.0f}s")

    
    cand_pairs = {}
    for typ in a.types:
        seen = {}
        for seed, _, _ in folds:
            for (v, i, j, tag) in pools[seed].get(typ, []):
                key = (int(min(i, j)), int(max(i, j)), typ)
                seen[key] = seen.get(key, 0) + 1
        cand_pairs[typ] = seen
    total_pairs = sum(len(v) for v in cand_pairs.values())
    say(f"  [1] Total candidate pairs {total_pairs} (by type: "
        + ", ".join(f"{t}={len(v)}" for t, v in cand_pairs.items()) + ")")

    
    
    
    
    _set_threads(a.threads_per_job)
    Xfix = np.ones((n, 1))
    base = {}
    for seed, tr, te in folds:
        gA, ya, _ = Q.fit_gebv(y, Xfix, K, ["A", "D", agg], tr, te)
        if gA is not None:
            base[seed] = (Q.pcc(ya, gA), ya, tr, te)
    _V.update(X=X, y=y, Ha=Ha, Hd=Hd, Xc=Xc, K=K, agg=agg, Xfix=Xfix,
              snp_names=snp_names, chrom=chrom, pos=pos, base=base, Q=Q)
    say(f"  [parent process] baseline initialized, {len(base)}/{a.folds} folds available, "
        f"forking {a.jobs} worker processes (inheriting memory without reloading)")

    
    res_path = os.path.join(a.out, "per_pair_per_fold.csv")
    done = set()
    
    
    
    
    if os.path.exists(res_path) and os.path.getsize(res_path) > 0:
        try:
            prev = pd.read_csv(res_path)
        except pd.errors.EmptyDataError:
            prev = None
        if prev is not None and len(prev):
            done = {(r.snp_i, r.snp_j, int(r.seed)) for r in prev.itertuples()}
            say(f"  [2] resume mode: existing {len(done)} pair-fold units")
        else:
            say(f"  [2] {res_path} exists but is empty (left by an interrupted previous run), "
                f"treating as pending")
    elif os.path.exists(res_path):
        say(f"  [2] {res_path} is an empty zero-byte file (left by an interrupted previous run), "
            f"treating as pending")

    tasks = []
    for typ, seen in cand_pairs.items():
        for (i, j, _t) in seen:
            for seed, _, _ in folds:
                if (snp_names[i], snp_names[j], seed) in done:
                    continue
                tasks.append((i, j, typ, seed))
    say(f"  [2] pending for evaluation {len(tasks)} pair-fold units, {a.jobs} processes in parallel")

    if tasks:
        t0 = time.time()
        n_done = 0
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            raise SystemExit(
                'This system does not support fork-based multiprocessing (common on non-Linux systems). This code relies on fork '
                'to share matrices and kernels built in the parent process without copying; using spawn '
                'would cause each worker to reload all data, making memory use grow linearly with --jobs and '
                'may cause out-of-memory failures. Run on Linux or '
                'use --jobs 1 for serial execution.')
        with open(res_path, "a") as f:
            write_header = not done and os.path.getsize(res_path) == 0 \
                if os.path.exists(res_path) else True
            with ProcessPoolExecutor(max_workers=a.jobs, mp_context=ctx,
                                     initializer=_set_threads,
                                     initargs=(a.threads_per_job,)) as ex:
                futs = [ex.submit(_val_cell, t) for t in tasks]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r is None:
                        continue
                    row = pd.DataFrame([r])
                    row.to_csv(f, header=write_header, index=False)
                    write_header = False
                    f.flush()
                    n_done += 1
                    if n_done % 50 == 0:
                        el = time.time() - t0
                        rate = n_done / el
                        eta = (len(tasks) - n_done) / rate / 60 if rate else 0
                        say(f"  [2] {n_done}/{len(tasks)}  "
                            f"{el/60:.0f}min  ETA {eta:.0f}min")
        say(f"  [2] Validation completed; elapsed time {(time.time()-t0)/60:.0f} min")

    R = pd.read_csv(res_path)

    
    rows = []
    for (si, sj), g in R.groupby(["snp_i", "snp_j"]):
        nf = len(g); npos = int((g.d_vs_AGG > 0).sum())
        rows.append(dict(
            trait=a.trait, type=g.tag.iloc[0], snp_i=si, snp_j=sj,
            chr_i=int(g.chr_i.iloc[0]), chr_j=int(g.chr_j.iloc[0]),
            n_folds_tested=nf, n_folds_improved=npos,
            all_folds=bool(npos == nf and nf == a.folds),
            mean_d=float(g.d_vs_AGG.mean()), min_d=float(g.d_vs_AGG.min()),
            max_d=float(g.d_vs_AGG.max())))
    S = pd.DataFrame(rows).sort_values(
        ["all_folds", "min_d", "mean_d"], ascending=[False, False, False])
    S.to_csv(os.path.join(a.out, "pair_summary.csv"), index=False)

    
    usable = S[(S.all_folds) & (S.min_d > 0)].copy()
    usable.to_csv(os.path.join(a.out, "usable_pairs.csv"), index=False)
    say(f"\n  Usable epistatic pairs:{len(usable)} / {len(S)} "
        f" (Criterion: positive in all {a.folds} folds and min_d > 0)")
    if len(usable):
        say(usable[["snp_i", "snp_j", "min_d", "mean_d"]].head(20)
            .round(5).to_string(index=False))

    
    per_fold_frac = {seed: float((R[R.seed == seed].d_vs_AGG > 0).mean())
                     for seed, _, _ in folds}
    jdump(dict(per_fold_improve_fraction=per_fold_frac,
               note='Descriptive only: a fold value near 1.0 indicates weak discrimination; it remains in the prespecified rule.'),
          os.path.join(a.out, "per_fold_discrimination.json"))

    from allocation_core import run_strategies

    if len(usable) == 0:
        say('\n  [3] No validated epistatic pairs -> allocation for this trait falls back to additive-only (ADD)')
        summ = run_strategies(
            a, X, y, chrom, pos, snp_names, Ha, Hd, Xc, K, meta,
            agg, sel=[], out_dir=a.out)
    else:
        sel = [(1.0, name_to_idx[r.snp_i], name_to_idx[r.snp_j], r.type)
               for r in usable.itertuples()]
        say(f"\n  [3] {len(sel)} itemsusable pairs -> additive-preserving allocation")
        summ = run_strategies(
            a, X, y, chrom, pos, snp_names, Ha, Hd, Xc, K, meta,
            agg, sel=sel, out_dir=a.out)

    say("\n" + "=" * 78)
    say(summ.round(4).to_string(index=False))
    say("=" * 78)
    jdump(dict(done=True, n_usable_pairs=len(usable),
               n_candidate_pairs=total_pairs), status_p)
    say(f"\n-> {a.out}/  (STATUS.json, pair_summary.csv, usable_pairs.csv, "
        f"{a.trait}_strategy_summary.csv etc.)")


if __name__ == "__main__":
    main()