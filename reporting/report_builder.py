#!/usr/bin/env python3
"""Build a concise, traceable English project report from existing outputs."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
import json
import pandas as pd

TEXT_SUFFIXES = {".txt", ".log", ".json", ".md"}
TABLE_SUFFIXES = {".csv"}


def _csv_preview(path: Path, limit: int = 8) -> str:
    try:
        df = pd.read_csv(path, nrows=limit)
        header = "| " + " | ".join(map(str, df.columns)) + " |"
        rule = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
                for row in df.itertuples(index=False, name=None)]
        return "\n".join([header, rule] + body)
    except Exception as exc:
        return f"_Preview unavailable: {exc}_"


def build_project_report(project_root: str | Path, output_dir: str | Path | None = None) -> tuple[Path, Path]:
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else project_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_root = project_root / "results"
    inputs_root = project_root / "inputs"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    input_files = sorted(p for p in inputs_root.rglob("*") if p.is_file()) if inputs_root.exists() else []
    result_files = sorted(p for p in results_root.rglob("*") if p.is_file()
                          and p.name not in {"ADEPT_Project_Report.md", "ADEPT_Project_Report.html"}) if results_root.exists() else []

    lines = [
        "# ADEPT Project Report", "",
        f"- Generated: {now}",
        f"- Project: {project_root.name}",
        "- Software: ADEPT 2.0.0",
        "- Report scope: files currently present in this project workspace; no analyses were rerun to create this report.",
        "", "## Input inventory", "",
    ]
    if input_files:
        for p in input_files:
            lines.append(f"- `{p.relative_to(project_root).as_posix()}` ({p.stat().st_size:,} bytes)")
    else:
        lines.append("No input files were found in the project workspace.")

    lines += ["", "## Result inventory", ""]
    if result_files:
        for p in result_files:
            lines.append(f"- `{p.relative_to(project_root).as_posix()}` ({p.stat().st_size:,} bytes)")
    else:
        lines.append("No result files were found in the project workspace.")

    csv_files = [p for p in result_files if p.suffix.lower() == ".csv"]
    for p in csv_files[:30]:
        lines += ["", f"### {p.name}", "", _csv_preview(p), ""]

    json_files = [p for p in result_files if p.suffix.lower() == ".json"]
    for p in json_files[:20]:
        lines += ["", f"### Metadata: {p.name}", ""]
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            lines.append("```json")
            lines.append(json.dumps(data, indent=2, ensure_ascii=False)[:12000])
            lines.append("```")
        except Exception as exc:
            lines.append(f"Metadata could not be read: {exc}")

    lines += [
        "", "## Interpretation and provenance notes", "",
        "- This report inventories existing files and previews available CSV/JSON outputs. It does not recompute genetic models, calibration, bootstrap, max-T, SNP-pair discovery, or image segmentation.",
        "- Check each result's provenance, population, trait, sample IDs, model, and analysis settings before interpretation.",
        "- A five-of-five SNP-pair retention result is a predictive prioritisation criterion, not a conventional SNP-level significance test or FDR-controlled discovery.",
        "- Archived manuscript max-T results, when displayed in the Research Results page, are reference results from the original study populations and are not transferable to a new dataset.",
        "",
    ]
    md = "\n".join(lines)
    md_path = output_dir / "ADEPT_Project_Report.md"
    md_path.write_text(md, encoding="utf-8")

    html_body = "<h1>ADEPT Project Report</h1>" + "<pre>" + escape(md) + "</pre>"
    html_doc = "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>ADEPT Project Report</title><style>body{font:15px/1.55 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#17202a}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:24px;border-radius:10px}</style></head><body>" + html_body + "</body></html>"
    html_path = output_dir / "ADEPT_Project_Report.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return md_path, html_path
