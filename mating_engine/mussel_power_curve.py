#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module calibration: what can the dominance and epistasis screens actually detect?

WHY THIS RUN IS THE ONE THAT MATTERS
------------------------------------
The screen reports "no epistasis" for 15 of 15 mussel traits. A module that
never reports a positive and a module that is broken produce the same output.
Before that verdict can be handed to a breeder -- or written into a paper --
the module has to state two numbers:

    FALSE-POSITIVE RATE   how often it declares epistasis when there is none.
                          This is the injection=0.00 row. It is the error rate
                          of the decision rule, and it is the number a breeder
                          is entitled to ask for.
    DETECTION LIMIT       the smallest injected variance it reliably finds.
                          Below this, "not detected" means nothing.

With both, "no epistasis in 15/15 traits" becomes "any epistatic variance above
X would have been found; none of the fifteen reaches X". Without them it is an
uninterpretable null.

Note this cuts the same way whichever story the paper tells. As evidence for a
negative claim it is the calibration; as validation of a software module it is
the benchmark. Same computation, different section.

WHAT IS INJECTED
----------------
Traits are simulated on the REAL genotypes, so real LD, real relatedness and
real family structure are preserved. Variance is partitioned exactly:

    var_A + var_D + var_E + residual = 1

The default generating model draws the epistatic component from the SAME kernel
the screen later tests with (K_MULT_t). That is deliberately the most
favourable case possible: the model is perfectly specified. The resulting curve
is therefore an UPPER BOUND on power. Real epistasis will not align this
neatly with the kernel, so true detection limits are worse than what this
prints -- which makes a negative result stronger, not weaker.

--misspecified adds a second arm where the epistatic component is built from
products of randomly chosen SNP pairs instead, giving a more realistic lower
bound. It costs a second pass, so it is off by default.

FIRST RUN THIS
--------------
    python mussel_power_curve.py --one_cell

It runs a single replicate at a single level and prints the wall clock, so the
full grid can be budgeted from a measurement instead of a guess. Then:

    python mussel_power_curve.py --module both --levels 0 0.02 0.05 0.10 0.20 \
        --reps 10 --splits 30
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mussel_pipeline as M
import pig_epik_pipeline_v6 as P
import pig_epistasis_pipeline as Q


# ---------------------------------------------------------------- simulation
class Sampler:
    """Draws components from each kernel. Eigendecomposed once, reused."""

    def __init__(self, K, keys):
        self.chol = {}
        for k in keys:
            if k not in K:
                continue
            d, U = np.linalg.eigh(K[k])
            self.chol[k] = U * np.sqrt(np.maximum(d, 0))[None, :]
        self.n = next(iter(self.chol.values())).shape[0]

    def draw(self, key, rng):
        g = self.chol[key] @ rng.normal(0, 1, self.n)
        return (g - g.mean()) / (g.std() + 1e-12)


def pairwise_epistasis(Ha, chrom, n_pairs, rng):
    """
    Epistatic component built from products of random trans SNP pairs.
    Deliberately NOT from the kernel: this is the misspecified arm.
    """
    m = Ha.shape[1]
    g = np.zeros(Ha.shape[0])
    tries = 0
    made = 0
    while made < n_pairs and tries < n_pairs * 20:
        tries += 1
        i, j = rng.integers(0, m, 2)
        if chrom[i] == chrom[j]:
            continue
        g += rng.normal() * (Ha[:, i] * Ha[:, j])
        made += 1
    return (g - g.mean()) / (g.std() + 1e-12)


def simulate(sampler, rng, var_a, var_d, var_e, epi_vec=None):
    """Build a phenotype with the requested variance partition."""
    y = np.sqrt(var_a) * sampler.draw("A", rng)
    if var_d > 0:
        y = y + np.sqrt(var_d) * sampler.draw("D", rng)
    if var_e > 0:
        e = epi_vec if epi_vec is not None else sampler.draw("MULT_t", rng)
        y = y + np.sqrt(var_e) * e
    resid = max(1.0 - var_a - var_d - var_e, 1e-6)
    return y + np.sqrt(resid) * rng.normal(0, 1, len(y))


# ---------------------------------------------------------------- one screen
def screen_once(y, K, labels, cfg, n_splits, module, n_boot):
    """
    Returns (mean dPCC, pos_frac) for the requested module.
      dominance -> A+D over A
      epistasis -> A+D+MULT_t over A+D
    """
    n = len(y)
    Xfix = np.ones((n, 1))
    if module == "dominance":
        lo, hi = ["A"], ["A", "D"]
    else:
        lo, hi = ["A", "D"], ["A", "D", "MULT_t"]
    ds = []
    for si in range(n_splits):
        seed = cfg.SEED + si * 101
        tr, te = Q.make_split(n, labels, "random", cfg.TEST_FRAC, seed)
        g0, ya, _ = Q.fit_gebv(y, Xfix, K, lo, tr, te)
        g1, _, _ = Q.fit_gebv(y, Xfix, K, hi, tr, te)
        if g0 is None or g1 is None:
            continue
        d, _, _ = Q.boot_delta(ya, g0, g1, n_boot, seed)
        ds.append(d)
    ds = np.asarray(ds)
    if len(ds) == 0:
        return np.nan, np.nan
    return float(ds.mean()), float(np.mean(ds > 0))


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_vcf", default="ref_all_phased.vcf")
    ap.add_argument("--pheno", default="trait_imputed.csv")
    ap.add_argument("--cache", default="mussel_kernel_cache")
    ap.add_argument("--out", default="mussel_power")
    ap.add_argument("--module", default="both",
                    choices=["dominance", "epistasis", "both"])
    ap.add_argument("--levels", nargs="*", type=float,
                    default=[0.0, 0.02, 0.05, 0.10, 0.20],
                    help="injected variance of the tested component")
    ap.add_argument("--h2", type=float, default=0.50,
                    help="total genetic variance; the injected component is "
                         "taken out of it, the rest is additive")
    ap.add_argument("--var_d_background", type=float, default=0.0,
                    help="dominance present while calibrating the epistasis "
                         "module (set >0 to test under a realistic background)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--thresholds", nargs="*", type=float,
                    default=[0.70, 0.80, 0.90])
    ap.add_argument("--misspecified", action="store_true",
                    help="add an arm where epistasis comes from random SNP "
                         "pair products rather than from the kernel")
    ap.add_argument("--n_pairs", type=int, default=200)
    ap.add_argument("--one_cell", action="store_true",
                    help="run a single replicate and report the wall clock")
    a = ap.parse_args()

    cfg = M.CFG()
    cfg.REF_VCF, cfg.PHENO, cfg.CACHE_DIR = a.ref_vcf, a.pheno, a.cache
    cfg.OUT_DIR = a.out
    os.makedirs(cfg.OUT_DIR, exist_ok=True)

    ref = M.load_population(cfg)
    G, chrom = ref["G"], ref["chrom"]
    Ha, Hd = P.noia(G)
    qcfg = Q.CFG()
    qcfg.BFILE, qcfg.CACHE_DIR = "mussel", cfg.CACHE_DIR
    K, meta = Q.build_kernels(qcfg, G, Ha, Hd, chrom, keep_xc=False)
    labels, _ = P.structure_clusters(K["A"], None, 10, cfg.SEED)
    sampler = Sampler(K, ["A", "D", "MULT_t"])
    M.say(f"[setup] n={G.shape[0]}  m={G.shape[1]}  splits={a.splits}")

    modules = (["dominance", "epistasis"] if a.module == "both" else [a.module])

    # ---- budget probe -----------------------------------------------------
    if a.one_cell:
        M.say("\n[one_cell] single replicate, injection 0.10, "
              f"{modules[0]} module")
        rng = np.random.default_rng(0)
        va = a.h2 - 0.10
        y = simulate(sampler, rng, va, 0.0, 0.10)
        t0 = time.time()
        d, pf = screen_once(y, K, labels, cfg, a.splits, modules[0], a.boot)
        el = time.time() - t0
        M.say(f"    dPCC {d:+.5f}  pos_frac {pf:.2f}")
        M.say(f"    wall clock for ONE cell: {el/60:.2f} min")
        grid = len(a.levels) * a.reps * len(modules)
        M.say(f"\n    full grid = {len(a.levels)} levels x {a.reps} reps "
              f"x {len(modules)} module(s) = {grid} cells")
        M.say(f"    projected total: {grid*el/3600:.1f} h "
              f"(measured, not guessed)")
        M.say("    adjust --reps / --levels before launching the full run")
        return

    # ---- full grid --------------------------------------------------------
    rows = []
    t0 = time.time()
    for module in modules:
        arms = ["kernel"] + (["misspecified"] if
                             (a.misspecified and module == "epistasis") else [])
        for arm in arms:
            for lvl in a.levels:
                for rep in range(a.reps):
                    rng = np.random.default_rng(9000 + rep)
                    var_t = lvl
                    if module == "dominance":
                        var_d, var_e = var_t, 0.0
                    else:
                        var_d, var_e = a.var_d_background, var_t
                    var_a = max(a.h2 - var_d - var_e, 1e-6)
                    epi_vec = None
                    if arm == "misspecified" and var_e > 0:
                        epi_vec = pairwise_epistasis(Ha, chrom, a.n_pairs, rng)
                    y = simulate(sampler, rng, var_a, var_d, var_e, epi_vec)
                    d, pf = screen_once(y, K, labels, cfg, a.splits,
                                        module, a.boot)
                    rows.append(dict(module=module, arm=arm, injected=lvl,
                                     rep=rep, dPCC=d, pos_frac=pf))
                done = len(rows)
                M.say(f"    {module}/{arm} injected={lvl:.2f} done "
                      f"({done} cells, {(time.time()-t0)/60:.1f} min)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(cfg.OUT_DIR, "power_raw.csv"), index=False)

    recs = []
    for (module, arm, lvl), g in R.groupby(["module", "arm", "injected"]):
        rec = dict(module=module, arm=arm, injected=lvl, n_reps=len(g),
                   mean_dPCC=float(g.dPCC.mean()),
                   sd_dPCC=float(g.dPCC.std()))
        for th in a.thresholds:
            rec[f"detect_at_{th:.2f}"] = float(
                np.mean((g.pos_frac >= th) & (g.dPCC > 0)))
        recs.append(rec)
    S = pd.DataFrame(recs).sort_values(["module", "arm", "injected"])
    S.to_csv(os.path.join(cfg.OUT_DIR, "power_summary.csv"), index=False)

    M.say("\n" + "=" * 74)
    M.say("CALIBRATION")
    M.say("=" * 74)
    M.say(S.round(4).to_string(index=False))

    M.say("\n  The injected=0.00 row is the FALSE-POSITIVE RATE of the")
    M.say("  decision rule at each threshold. That is the number to quote")
    M.say("  when telling a breeder how often the rule misfires.")
    M.say("  The smallest injected level whose detection rate clears ~0.80")
    M.say("  is the DETECTION LIMIT. Observed effects below it cannot be")
    M.say("  called absent -- only undetectable.")
    M.say("\n  Observed for comparison (mussel, real data):")
    M.say("    dominance  phe4  dPCC +0.04052  pos_frac 0.89 (100 splits)")
    M.say("    epistasis  best of 15 traits, none passing")
    M.say("\n  Remember the kernel arm is an upper bound on power: the")
    M.say("  generating model matches the tested kernel exactly. Real")
    M.say("  epistasis will do worse. Run --misspecified for the other end.")
    M.say(f"\nDone in {(time.time()-t0)/60:.1f} min -> {cfg.OUT_DIR}/")


if __name__ == "__main__":
    main()
