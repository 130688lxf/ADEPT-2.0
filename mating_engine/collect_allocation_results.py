#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""See the ADEPT English documentation for method and usage details."""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

STRATEGY_ORDER = ["ADD", "ADD+DOM", "FULL_naive", "two_stage",
                  "weighted", "add_floor"]


def say(*a):
    print(*a, flush=True)


def trait_from_dir(d):
    return re.sub(r"^(alloc_|pairval_|pipe_)", "", os.path.basename(d.rstrip("/")))


def collect_alloc(pattern, species):
    rows = []
    for d in sorted(glob.glob(pattern)):
        if not os.path.isdir(d):
            continue
        t = trait_from_dir(d)
        f = os.path.join(d, f"{t}_strategy_summary.csv")
        if not os.path.exists(f):
            cand = glob.glob(os.path.join(d, "*_strategy_summary.csv"))
            if not cand:
                say(f"  [skipped] {d}: does not contain any *_strategy_summary.csv file")
                continue
            f = cand[0]
        df = pd.read_csv(f)
        df.insert(0, "species", species)
        if "trait" not in df.columns:
            df.insert(1, "trait", t)
        rows.append(df)
        say(f"  [loaded] {f}  ({len(df)} strategies)")
    return pd.concat(rows, ignore_index=True) if rows else None


def collect_pairs(pattern, species):
    rows = []
    for d in sorted(glob.glob(pattern)):
        if not os.path.isdir(d):
            continue
        t = trait_from_dir(d)
        ps = os.path.join(d, "pair_summary.csv")
        up = os.path.join(d, "usable_pairs.csv")
        n_cand = n_pass = np.nan
        if os.path.exists(ps) and os.path.getsize(ps):
            S = pd.read_csv(ps)
            n_cand = len(S)
        if os.path.exists(up) and os.path.getsize(up):
            U = pd.read_csv(up)
            n_pass = len(U)
        elif not np.isnan(n_cand):
            n_pass = 0
        if np.isnan(n_cand) and np.isnan(n_pass):
            continue
        rows.append(dict(species=species, trait=t,
                         n_candidate_pairs=n_cand, n_usable_pairs=n_pass,
                         pass_rate=(n_pass / n_cand
                                    if n_cand and not np.isnan(n_cand) else np.nan)))
        say(f"  [pair candidates] {t}: {n_pass:.0f}/{n_cand:.0f}")
    return pd.DataFrame(rows) if rows else None


def make_main_table(full):
    """See the ADEPT English documentation for method and usage details."""
    out = []
    for (sp, t), g in full.groupby(["species", "trait"], sort=False):
        g = g.set_index("strategy")
        rec = {"species": sp, "trait": t}
        rec["n_pairs_used"] = int(g["n_pairs_used"].iloc[0]) if "n_pairs_used" in g else np.nan
        for s in STRATEGY_ORDER:
            if s not in g.index:
                continue
            r = g.loc[s]
            rec[f"{s}|add_ret"] = round(float(r.add_retained_vs_ADD), 3)
            rec[f"{s}|gv_full"] = round(float(r.mean_gv_full), 4)
            rec[f"{s}|changed"] = int(r.crosses_changed)
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default=None)
    ap.add_argument("--alloc_glob", default=None)
    ap.add_argument("--pairs_glob", default=None)
    ap.add_argument("--merge", nargs="+", default=None,
                    help='Merge previously generated output directories into final summary tables')
    ap.add_argument("--out", default="alloc_tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.merge:
        fulls, invs = [], []
        for d in a.merge:
            f = os.path.join(d, "Table_allocation_full.csv")
            i = os.path.join(d, "Table_pairs_inventory.csv")
            if os.path.exists(f):
                fulls.append(pd.read_csv(f)); say(f"  [merged] {f}")
            if os.path.exists(i):
                invs.append(pd.read_csv(i))
        if not fulls:
            raise SystemExit('The --merge directory does not contain Table_allocation_full.csv')
        full = pd.concat(fulls, ignore_index=True)
        inv = pd.concat(invs, ignore_index=True) if invs else None
    else:
        if not (a.species and a.alloc_glob):
            raise SystemExit('Provide --species and --alloc_glob, or use --merge')
        say(f"[allocation] scanning {a.alloc_glob}")
        full = collect_alloc(a.alloc_glob, a.species)
        if full is None:
            raise SystemExit('No strategy_summary.csv files were found')
        inv = None
        if a.pairs_glob:
            say(f"[pair candidates] scanning {a.pairs_glob}")
            inv = collect_pairs(a.pairs_glob, a.species)

    full.to_csv(os.path.join(a.out, "Table_allocation_full.csv"), index=False)
    main_t = make_main_table(full)
    main_t.to_csv(os.path.join(a.out, "Table_allocation_main.csv"), index=False)
    if inv is not None:
        inv.to_csv(os.path.join(a.out, "Table_pairs_inventory.csv"), index=False)

    lines = []
    def P(s=""):
        lines.append(s); say(s)

    P("\n" + "=" * 88)
    P('Per trait and strategy: additive retention, total score, and changed crosses')
    P("=" * 88)
    for (sp, t), g in full.groupby(["species", "trait"], sort=False):
        npu = int(g["n_pairs_used"].iloc[0]) if "n_pairs_used" in g else 0
        evf = float(g["epi_var_frac"].iloc[0]) if "epi_var_frac" in g else float("nan")
        tag = '  <- No usable pair; reverted to additive-only' if len(g) == 1 else ""
        P(f"\n{sp}  {t}   (used {npu} pairs, epi_var_frac={evf:.4f}){tag}")
        g2 = g.set_index("strategy").reindex(
            [s for s in STRATEGY_ORDER if s in set(g.strategy)])
        for s, r in g2.iterrows():
            
            
            def gv(col, default=float("nan")):
                v = r.get(col, default) if hasattr(r, "get") else default
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return default
            P(f"   {s:<12} additive retention {gv('add_retained_vs_ADD'):6.3f}   "
              f"total score {gv('mean_gv_full'):9.4f}   "
              f"changed crosses {int(gv('crosses_changed', 0)):3d}   "
              f"overlap {gv('overlap_with_ADD'):.2f}   F {gv('mean_F'):.4f}")

    if inv is not None and len(inv):
        P("\n" + "=" * 88)
        P('Inventory of usable epistatic pairs')
        P("=" * 88)
        for _, r in inv.iterrows():
            P(f"   {r.species:<7} {r.trait:<8} {r.n_usable_pairs:>3.0f} / "
              f"{r.n_candidate_pairs:>4.0f}  = {r.pass_rate*100:5.2f}%")

    
    P("\n" + "=" * 88)
    P('Across traits: median additive retention and median number of changed crosses by strategy')
    P("=" * 88)
    for s in STRATEGY_ORDER:
        g = full[full.strategy == s]
        if not len(g):
            continue
        P(f"   {s:<12} median additive retention {g.add_retained_vs_ADD.median():6.3f}"
          f"   median changed crosses {g.crosses_changed.median():5.1f}"
          f"   (n={len(g)} traits)")

    with open(os.path.join(a.out, "allocation_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    P(f"\n-> {a.out}/Table_allocation_full.csv")
    P(f"-> {a.out}/Table_allocation_main.csv")
    if inv is not None:
        P(f"-> {a.out}/Table_pairs_inventory.csv")
    P(f"-> {a.out}/allocation_summary.txt")


if __name__ == "__main__":
    main()
