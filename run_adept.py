#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADEPT command-line entry point. Study files are accessed only when an explicit workflow is launched."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "mating_engine"
ENTRY = ENGINE / "mateagent.py"


def _load_config(path: str) -> dict:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise SystemExit(f"Config file not found: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Invalid JSON config {p}: {exc}")
    if not isinstance(cfg, dict):
        raise SystemExit("Config root must be a JSON object")
    missing = [k for k in ("geno", "pheno", "traits") if not cfg.get(k)]
    if missing:
        raise SystemExit("Config is missing required keys: " + ", ".join(missing))
    if not isinstance(cfg["traits"], list) or not cfg["traits"]:
        raise SystemExit("`traits` must be a non-empty JSON list")
    return cfg


def cmd_run(args):
    _load_config(args.config)  # validates config structure only; no study data are opened here
    config_path = Path(args.config).expanduser().resolve()
    run_cwd = str(config_path.parent)  # relative input/output paths resolve beside the JSON config
    cmd = [sys.executable, str(ENTRY), "--config", str(config_path)]
    if args.manifest_only:
        # Avoid editing the user's config: pass a temporary config in this package's runtime folder.
        import tempfile
        cfg = _load_config(args.config)
        cfg["manifest_only"] = True
        runtime = ROOT / "runtime"
        runtime.mkdir(exist_ok=True)
        tmp = runtime / "manifest_only_config.json"
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        cmd = [sys.executable, str(ENTRY), "--config", str(tmp)]
    return subprocess.call(cmd, cwd=run_cwd)


def cmd_selftest(_args):
    # The upstream full self-test uses generated synthetic VCF/phenotype fixtures.
    # It does not read any user data and may take several minutes.
    return subprocess.call([sys.executable, str(ENTRY), "--selftest"], cwd=str(ENGINE))


def cmd_doctor(_args):
    packages = ["numpy", "pandas", "scipy", "sklearn", "matplotlib"]
    failed = False
    for name in packages:
        spec = importlib.util.find_spec(name)
        status = "OK" if spec else "MISSING"
        print(f"[{status}] {name}")
        failed |= spec is None
    print("[INFO] This check does not open phenotype/genotype files or images.")
    print(f"[INFO] ADEPT root: {ROOT}")
    return 1 if failed else 0


def cmd_phenotype(args):
    # The image module opens only the image directory and explicit checkpoint
    # path supplied by the user at execution time. No data are bundled here.
    cmd = [
        sys.executable, "-m", "image_phenotyping.predict_and_quantify",
        "--image-dir", args.image_dir,
        "--checkpoint", args.checkpoint,
        "--output-dir", args.output_dir,
        "--model", args.model,
        "--base-width", str(args.base_width),
        "--device", args.device,
        "--image-size", str(args.image_height), str(args.image_width),
        "--probability-threshold", str(args.probability_threshold),
    ]
    if args.save_overlays:
        cmd.append("--save-overlays")
    if args.flat:
        cmd.append("--flat")
    return subprocess.call(cmd, cwd=str(ROOT))


def cmd_pp(args):
    cmd = [
        sys.executable, "-m", "image_phenotyping.calculate_pp",
        "--image-dir", args.image_dir,
        "--mask-dir", args.mask_dir,
        "--output-csv", args.output_csv,
        "--image-size", str(args.image_height), str(args.image_width),
    ]
    if args.flat:
        cmd.append("--flat")
    return subprocess.call(cmd, cwd=str(ROOT))


def cmd_pair_summary(args):
    from mating_engine.pair_results import summarise_pair_file
    audit = summarise_pair_file(args.input, args.out)
    print(json.dumps(audit, indent=2))
    return 0


def cmd_report(args):
    from reporting.report_builder import build_project_report
    md_path, html_path = build_project_report(args.project_root, args.out)
    print(f"Markdown report: {md_path}")
    print(f"HTML report: {html_path}")
    return 0


def main():
    p = argparse.ArgumentParser(prog="ADEPT", description="ADEPT genomic breeding decision-support system")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the decision pipeline from a JSON config")
    r.add_argument("--config", required=True)
    r.add_argument("--manifest-only", action="store_true", help="generate the input/capability manifest only")
    r.set_defaults(func=cmd_run)
    q = sub.add_parser("quickcheck", help="run fast import and synthetic-math checks; no study files are opened")
    def _quickcheck(_args):
        return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"], cwd=str(ROOT))
    q.set_defaults(func=_quickcheck)
    s = sub.add_parser("synthetic-selftest", help="run the upstream full synthetic-data self-test (may take several minutes)")
    s.set_defaults(func=cmd_selftest)
    d = sub.add_parser("doctor", help="check core Python package availability only")
    d.set_defaults(func=cmd_doctor)

    im = sub.add_parser(
        "phenotype",
        help="run trained image segmentation and calculate %%PP from shell images",
    )
    im.add_argument("--image-dir", required=True)
    im.add_argument("--checkpoint", required=True)
    im.add_argument("--output-dir", required=True)
    im.add_argument("--model", default="full")
    im.add_argument("--base-width", type=int, default=64)
    im.add_argument("--device", default="auto")
    im.add_argument("--image-height", type=int, default=512)
    im.add_argument("--image-width", type=int, default=688)
    im.add_argument("--probability-threshold", type=float, default=0.5)
    im.add_argument("--save-overlays", action="store_true")
    im.add_argument("--flat", action="store_true")
    im.set_defaults(func=cmd_phenotype)

    pp = sub.add_parser(
        "calculate-pp",
        help="calculate %%PP from existing ROI masks and original shell images",
    )
    pp.add_argument("--image-dir", required=True)
    pp.add_argument("--mask-dir", required=True)
    pp.add_argument("--output-csv", required=True)
    pp.add_argument("--image-height", type=int, default=512)
    pp.add_argument("--image-width", type=int, default=688)
    pp.add_argument("--flat", action="store_true")
    pp.set_defaults(func=cmd_pp)

    ps = sub.add_parser("pair-summary", help="summarise an existing five-fold per-pair CSV; no model fitting")
    ps.add_argument("--input", required=True, help="Existing per-pair/per-fold result CSV")
    ps.add_argument("--out", required=True, help="Output directory")
    ps.set_defaults(func=cmd_pair_summary)

    rp = sub.add_parser("report", help="build an English report from existing project workspace outputs")
    rp.add_argument("--project-root", required=True)
    rp.add_argument("--out", default=None)
    rp.set_defaults(func=cmd_report)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
