#!/usr/bin/env python3
"""ADEPT 2.0 English research-software workspace."""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from mating_engine.pair_results import summarise_pair_folds
from reporting.report_builder import build_project_report
from research_reproducibility.genetic.results_view import load_frozen_maxT_results

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT / "workspace"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

st.set_page_config(
    page_title="ADEPT 2.0 | Genomic Breeding Agent",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(120,120,120,.18);}
    .adept-kicker {font-size: .78rem; letter-spacing: .13em; text-transform: uppercase; opacity: .68;}
    .adept-hero {padding: 1.25rem 1.4rem; border-radius: 16px; border: 1px solid rgba(120,120,120,.24);}
    .adept-muted {opacity: .72; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("._-")[:64] or "adept_project"


def project_paths(project_name: str) -> dict[str, Path]:
    root = WORKSPACE_ROOT / slugify(project_name)
    paths = {
        "root": root,
        "inputs": root / "inputs",
        "images": root / "inputs" / "shell_images",
        "checkpoints": root / "checkpoints",
        "configs": root / "configs",
        "results": root / "results",
        "cache": root / "cache",
        "logs": root / "logs",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def save_upload(uploaded, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(uploaded.getbuffer())
    return target.resolve()


def safe_extract_zip(zip_path: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError("The archive contains an unsafe path and was not extracted.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def read_vcf_sample_ids(path: Path) -> list[str]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#CHROM"):
                fields = line.rstrip("\n\r").split("\t")
                return fields[9:]
            if not line.startswith("#"):
                break
    return []


def read_plink_sample_ids(fam_path: Path) -> list[str]:
    df = pd.read_csv(fam_path, sep=r"\s+", header=None, dtype=str)
    if df.shape[1] < 2:
        return []
    return df.iloc[:, 1].dropna().astype(str).tolist()


def read_phenotypes(path: Path) -> tuple[pd.DataFrame, str, list[str]]:
    df = pd.read_csv(path)
    if df.empty or df.shape[1] < 2:
        raise ValueError("The phenotype CSV must contain an ID column and at least one trait column.")
    id_col = str(df.columns[0])
    traits = [
        str(c) for c in df.columns[1:]
        if pd.api.types.is_numeric_dtype(df[c])
    ]
    return df, id_col, traits


def run_command(command: list[str], cwd: Path, log_path: Path) -> tuple[int, str]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = proc.stdout or ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8", errors="replace")
    return proc.returncode, output


def load_session_paths() -> dict:
    return st.session_state.setdefault("adept_paths", {})


def assistant_message(question: str, paths: dict) -> str:
    q = question.lower()
    if any(k in q for k in ("vcf", "genotype", "plink", "phenotype", "upload", "data")):
        if not paths.get("phenotype") or not paths.get("genotype"):
            return "Start in **Data Intake**. Upload a phenotype CSV and either a phased VCF/VCF.GZ file or a complete PLINK BED/BIM/FAM set. ADEPT will then check the sample identifiers and trait columns."
        return "Your phenotype and genotype paths are available in this project workspace. Open **Genomic Workflow** to choose traits and generate a preflight manifest before launching any full analysis."
    if any(k in q for k in ("sex", "mating", "cross", "allocation", "parent")):
        if not paths.get("breeding_genotype") or not paths.get("sex"):
            return "Biological mating allocation requires a separate breeding-candidate genotype panel and an explicit sex-assignment CSV. The interface will keep allocation disabled until both are supplied."
        return "A breeding panel and sex file are present. In **Genomic Workflow**, allocation can be enabled for the supported single-trait workflow. Multi-trait allocation is not implemented and will not be approximated."
    if any(k in q for k in ("image", "shell", "pp", "segmentation", "checkpoint")):
        if not paths.get("checkpoint"):
            return "Open **Image Phenotyping**, upload a ZIP of shell images and a compatible trained checkpoint, then run Full-model inference to produce ROI masks and a %PP phenotype CSV."
        return "A checkpoint is present. Open **Image Phenotyping** to run inference. Afterward, inspect the predicted masks and confirm exact sample-ID matches before merging %PP into the phenotype table."
    if any(k in q for k in ("max-t", "maxt", "multiple testing", "joint inference")):
        return "Open Advanced Results → Joint max-T Reference to inspect the frozen 33-contrast manuscript result. It is an archived result for the original study populations, not a transferable calibration for a new dataset."
    if any(k in q for k in ("snp pair", "snp-pair", "pair validation", "five of five", "5/5")):
        return "Open Advanced Results → SNP Pair Results and upload an existing per-pair/per-fold CSV. ADEPT applies the five-of-five positive predictive-increment rule without refitting models or rerunning candidate discovery."
    if any(k in q for k in ("report", "export")):
        return "Open Run Center and select Generate English project report. ADEPT will inventory existing inputs and outputs without rerunning any analysis."
    if any(k in q for k in ("calibration", "null", "power", "simulation")):
        return "The existing calibration routines are carried over. ADEPT does not run them during installation or package checks. For a new dataset, calibration is optional in the current interface; if it is not run or supplied, negative screens remain labelled UNCALIBRATED."
    return "I can guide the current workflow: data intake, image-based %PP extraction, genomic preflight, single-trait analysis, and output review. This initial assistant is rule-based and does not invent or alter statistical results."


# Sidebar and project workspace
with st.sidebar:
    st.markdown("<div class='adept-kicker'>Genomic breeding workspace</div>", unsafe_allow_html=True)
    st.title("ADEPT 2.0")
    st.caption(f"{VERSION} · Integrated research release")
    project_name = st.text_input("Project name", value=st.session_state.get("project_name", "My_Breeding_Project"))
    st.session_state["project_name"] = project_name
    PATHS = project_paths(project_name)
    st.caption(f"Workspace: `{PATHS['root'].relative_to(ROOT)}`")
    page = st.radio(
        "Navigation",
        ["Overview", "Data Intake", "Image Phenotyping", "Genomic Workflow", "Advanced Results", "Run Center", "Workflow Assistant", "Documentation"],
        label_visibility="collapsed",
    )

SESSION_PATHS = load_session_paths()

# Header
c1, c2 = st.columns([4, 1])
with c1:
    st.markdown("<div class='adept-kicker'>Intelligent genomic breeding decision support</div>", unsafe_allow_html=True)
    st.title(page)
with c2:
    st.metric("Project status", "Integrated")

if page == "Overview":
    st.markdown(
        """
        <div class="adept-hero">
        <h2 style="margin:0 0 .35rem 0">From phenotype acquisition to trait-wise breeding decisions</h2>
        <div class="adept-muted">A unified workspace connecting image-derived phenotypes, genotype capability checks, existing genetic-analysis engines, and traceable outputs.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    cols = st.columns(4)
    cards = [
        ("Phenotype table", "Ready" if SESSION_PATHS.get("phenotype") else "Not uploaded"),
        ("Genotype panel", "Ready" if SESSION_PATHS.get("genotype") else "Not uploaded"),
        ("Segmentation checkpoint", "Ready" if SESSION_PATHS.get("checkpoint") else "Not uploaded"),
        ("Breeding panel + sex", "Ready" if SESSION_PATHS.get("breeding_genotype") and SESSION_PATHS.get("sex") else "Not complete"),
    ]
    for col, (label, value) in zip(cols, cards):
        with col:
            st.metric(label, value)
    st.subheader("Workflow")
    steps = [
        ("01", "Data Intake", "Upload genotype and phenotype data; inspect IDs and trait columns."),
        ("02", "Image Phenotyping", "Optionally run the final Full segmentation checkpoint and calculate %PP."),
        ("03", "Genomic Workflow", "Generate a preflight manifest, configure a trait-wise run, and review capability limits."),
        ("04", "Run Center", "Inspect logs, tables, and generated reports."),
    ]
    for number, title, desc in steps:
        with st.container(border=True):
            a, b = st.columns([1, 9])
            a.markdown(f"### {number}")
            b.markdown(f"**{title}**  \n{desc}")
    st.info("This is an initial integration layer around existing research code. It is not a claim of complete end-to-end validation or a universal species-ready commercial product.")

elif page == "Data Intake":
    st.markdown("Upload files to this project's local workspace. Uploaded study data are excluded from the Git repository by `.gitignore`.")
    phenotype_file = st.file_uploader("Phenotype table (CSV; first column = individual ID)", type=["csv"], key="phenotype_upload")
    if phenotype_file is not None:
        p = save_upload(phenotype_file, PATHS["inputs"] / "phenotypes.csv")
        SESSION_PATHS["phenotype"] = str(p)
        st.success(f"Saved phenotype table: {p.name}")

    geno_mode = st.radio("Reference genotype format", ["VCF / VCF.GZ", "PLINK BED/BIM/FAM"], horizontal=True)
    if geno_mode == "VCF / VCF.GZ":
        genotype_file = st.file_uploader("Reference phased VCF", type=["vcf", "gz"], key="reference_vcf_upload")
        if genotype_file is not None:
            p = save_upload(genotype_file, PATHS["inputs"] / genotype_file.name)
            SESSION_PATHS["genotype"] = str(p)
            SESSION_PATHS["genotype_format"] = "vcf"
            st.success(f"Saved genotype file: {p.name}")
    else:
        p1, p2, p3 = st.columns(3)
        bed = p1.file_uploader("PLINK BED", type=["bed"], key="plink_bed")
        bim = p2.file_uploader("PLINK BIM", type=["bim"], key="plink_bim")
        fam = p3.file_uploader("PLINK FAM", type=["fam"], key="plink_fam")
        if bed and bim and fam:
            plink_dir = PATHS["inputs"] / "plink_reference"
            plink_dir.mkdir(parents=True, exist_ok=True)
            save_upload(bed, plink_dir / "reference.bed")
            save_upload(bim, plink_dir / "reference.bim")
            fam_path = save_upload(fam, plink_dir / "reference.fam")
            SESSION_PATHS["genotype"] = str(plink_dir / "reference")
            SESSION_PATHS["genotype_format"] = "plink"
            SESSION_PATHS["plink_fam"] = str(fam_path)
            st.success("Saved the complete PLINK BED/BIM/FAM set.")
        else:
            st.caption("Upload all three PLINK files to activate this genotype input.")
        pheno_for_geno = st.file_uploader("Optional GCTA-format phenotype file required by the current PLINK loader", type=["phe", "txt"], key="plink_pheno")
        if pheno_for_geno is not None:
            p = save_upload(pheno_for_geno, PATHS["inputs"] / pheno_for_geno.name)
            SESSION_PATHS["pheno_for_geno"] = str(p)

    st.divider()
    st.subheader("Optional breeding-candidate inputs")
    b1, b2 = st.columns(2)
    with b1:
        breeding_file = st.file_uploader("Separate breeding-candidate phased VCF", type=["vcf", "gz"], key="breeding_vcf_upload")
        if breeding_file is not None:
            p = save_upload(breeding_file, PATHS["inputs"] / breeding_file.name)
            SESSION_PATHS["breeding_genotype"] = str(p)
            st.success(f"Saved breeding panel: {p.name}")
    with b2:
        sex_file = st.file_uploader("Candidate sex assignments (CSV)", type=["csv"], key="sex_upload")
        if sex_file is not None:
            p = save_upload(sex_file, PATHS["inputs"] / "candidate_sex.csv")
            SESSION_PATHS["sex"] = str(p)
            st.success("Saved sex-assignment table.")

    f1_file = st.file_uploader("Optional independent F1 family phenotype table (CSV)", type=["csv"], key="f1_upload")
    if f1_file is not None:
        p = save_upload(f1_file, PATHS["inputs"] / "f1_family_phenotypes.csv")
        SESSION_PATHS["f1_pheno"] = str(p)

    st.divider()
    st.subheader("Input checks")
    pheno_path = SESSION_PATHS.get("phenotype")
    geno_path = SESSION_PATHS.get("genotype")
    if pheno_path and Path(pheno_path).exists():
        try:
            pheno_df, id_col, traits = read_phenotypes(Path(pheno_path))
            st.write(f"**Phenotype rows:** {len(pheno_df):,}  ·  **ID column:** `{id_col}`  ·  **Numeric traits:** {len(traits)}")
            st.dataframe(pheno_df.head(8), use_container_width=True)
            if pheno_df[id_col].duplicated().any():
                st.error("Duplicate individual IDs detected in the phenotype table.")
            if not traits:
                st.warning("No numeric trait columns were detected after the first ID column.")
        except Exception as exc:
            st.error(f"Phenotype table check failed: {exc}")
    if geno_path and Path(geno_path).exists():
        try:
            if SESSION_PATHS.get("genotype_format") == "vcf":
                ids = read_vcf_sample_ids(Path(geno_path))
            else:
                ids = read_plink_sample_ids(Path(SESSION_PATHS["plink_fam"]))
            st.write(f"**Genotype sample IDs detected:** {len(ids):,}")
            if pheno_path and ids:
                df, id_col, _ = read_phenotypes(Path(pheno_path))
                pids = set(df[id_col].astype(str))
                gids = set(map(str, ids))
                overlap = len(pids & gids)
                st.metric("Exact ID overlap", f"{overlap:,} / {len(gids):,}")
                if overlap != len(gids):
                    st.warning("Some genotype IDs do not match phenotype IDs exactly. Review the ID mapping before analysis; ADEPT does not invent or rewrite identifiers.")
        except Exception as exc:
            st.warning(f"Genotype header check was not completed: {exc}")
    st.caption("For large genotype files, direct server-side paths may be preferable to browser upload. The current prototype uses explicit file uploads.")

elif page == "Image Phenotyping":
    st.markdown("Upload a ZIP archive of shell images and a compatible trained checkpoint. The system does not include study images or trained weights.")
    image_zip = st.file_uploader("Shell image archive (ZIP)", type=["zip"], key="shell_image_zip")
    if image_zip is not None:
        zip_path = save_upload(image_zip, PATHS["inputs"] / "shell_images.zip")
        try:
            n = safe_extract_zip(zip_path, PATHS["images"])
            SESSION_PATHS["image_dir"] = str(PATHS["images"])
            st.success(f"Extracted {n:,} files into the project image directory.")
        except Exception as exc:
            st.error(f"Could not extract image archive: {exc}")
    checkpoint = st.file_uploader("Trained Full-model checkpoint (.pth)", type=["pth", "pt"], key="segmentation_checkpoint")
    if checkpoint is not None:
        p = save_upload(checkpoint, PATHS["checkpoints"] / checkpoint.name)
        SESSION_PATHS["checkpoint"] = str(p)
        st.success(f"Saved checkpoint: {p.name}")
    image_dir_text = st.text_input("Or use an existing image directory on this machine", value=SESSION_PATHS.get("image_dir", ""))
    if image_dir_text.strip() and Path(image_dir_text).is_dir():
        SESSION_PATHS["image_dir"] = str(Path(image_dir_text).resolve())
    model_name = st.selectbox("Model architecture", ["full", "unet_ffe_mamba", "unet_mamba", "unet_acpm_mamba", "unet_ffe", "unet_acpm", "unet"] , index=0)
    device = st.selectbox("Compute device", ["auto", "cuda", "cpu"], index=0)
    save_overlays = st.checkbox("Save visual overlays for quality control", value=True)
    if st.button("Run segmentation and calculate %PP", type="primary", use_container_width=True):
        image_dir = SESSION_PATHS.get("image_dir")
        checkpoint_path = SESSION_PATHS.get("checkpoint")
        if not image_dir or not Path(image_dir).is_dir():
            st.error("Select or upload a valid shell-image directory first.")
        elif not checkpoint_path or not Path(checkpoint_path).is_file():
            st.error("Upload a compatible trained checkpoint first.")
        else:
            output_dir = PATHS["results"] / "image_phenotyping"
            command = [
                sys.executable, str(ROOT / "run_adept.py"), "phenotype",
                "--image-dir", str(image_dir), "--checkpoint", str(checkpoint_path),
                "--output-dir", str(output_dir), "--model", model_name, "--device", device,
            ]
            if save_overlays:
                command.append("--save-overlays")
            with st.spinner("Running image inference. Runtime depends on image count, checkpoint, and hardware..."):
                code, output = run_command(command, ROOT, PATHS["logs"] / "image_phenotyping.log")
            st.code(output[-12000:] if output else "No console output.")
            if code == 0:
                pp_csv = output_dir / "phenotype_results.csv"
                SESSION_PATHS["pp_results"] = str(pp_csv)
                st.success(f"Image phenotyping finished. Results: {pp_csv}")
            else:
                st.error(f"Image phenotyping exited with code {code}. See the log in the project workspace.")
    pp_path = SESSION_PATHS.get("pp_results")
    if pp_path and Path(pp_path).exists():
        st.subheader("%PP output preview")
        pp_df = pd.read_csv(pp_path)
        st.dataframe(pp_df.head(20), use_container_width=True)
        st.download_button("Download phenotype_results.csv", Path(pp_path).read_bytes(), file_name="phenotype_results.csv", mime="text/csv")
        if SESSION_PATHS.get("phenotype"):
            pheno_df = pd.read_csv(SESSION_PATHS["phenotype"])
            id_col = pheno_df.columns[0]
            if pheno_df[id_col].duplicated().any():
                st.error("Duplicate phenotype IDs detected. A one-to-one %PP merge cannot be performed.")
            elif pp_df["sample"].duplicated().any():
                st.error("Duplicate image sample IDs detected. Merge was not performed.")
            else:
                merged_preview = pheno_df.merge(
                    pp_df[["sample", "PP_percent"]], left_on=id_col, right_on="sample",
                    how="left", validate="one_to_one"
                )
                matched = int(merged_preview["sample"].notna().sum())
                unmatched = int(len(merged_preview) - matched)
                empty_roi = int((merged_preview["sample"].notna() & merged_preview["PP_percent"].isna()).sum())
                st.write(f"Exact ID matches: {matched:,} / {len(merged_preview):,}; unmatched phenotype IDs: {unmatched:,}; matched images with missing %PP (e.g. EMPTY_ROI): {empty_roi:,}")
                allow_partial = False
                if unmatched:
                    allow_partial = st.checkbox(
                        "I have reviewed the unmatched IDs and explicitly allow a partial %PP merge.",
                        key="confirm_partial_pp_merge"
                    )
                    st.warning("Partial matching is blocked by default. Confirm the unmatched IDs before creating a merged table.")
                can_merge = matched > 0 and (unmatched == 0 or allow_partial)
                if st.button("Save merged phenotype table", disabled=not can_merge, key="save_pp_merge"):
                    merged = merged_preview.drop(columns=["sample"])
                    merged_path = PATHS["inputs"] / "phenotypes_with_PP.csv"
                    merged.to_csv(merged_path, index=False)
                    SESSION_PATHS["phenotype_with_pp"] = str(merged_path)
                    st.success(f"Merged table saved separately: {merged_path.name}. {matched:,} records matched; {unmatched:,} remain missing. Original phenotype data remain unchanged.")
        merged_path_text = SESSION_PATHS.get("phenotype_with_pp")
        if merged_path_text and Path(merged_path_text).exists():
            if st.checkbox("Use the merged %PP table for the next genomic workflow", key="activate_pp_table"):
                SESSION_PATHS["phenotype"] = str(Path(merged_path_text).resolve())
                st.success("The merged %PP table is now selected for the genomic workflow.")

elif page == "Genomic Workflow":
    st.markdown("Configure the existing trait-wise genomic workflow. The interface does not run calibration during installation or preflight.")
    phenotype_path = SESSION_PATHS.get("phenotype")
    genotype_path = SESSION_PATHS.get("genotype")
    if not phenotype_path or not Path(phenotype_path).exists() or not genotype_path or not Path(genotype_path).exists():
        st.warning("Upload a phenotype table and a reference genotype panel in Data Intake first.")
    else:
        pheno_df, id_col, available_traits = read_phenotypes(Path(phenotype_path))
        g1, g2 = st.columns(2)
        with g1:
            species = st.selectbox("Population / species profile", ["H. cumingii", "Duroc pig", "Rice", "Other (experimental)"])
            traits = st.multiselect("Traits to analyse independently", available_traits, default=available_traits[:1])
        with g2:
            seed = st.number_input("Random seed", min_value=1, max_value=2_147_483_647, value=2024, step=1)
            min_n = st.number_input("Minimum sample size", min_value=20, max_value=100000, value=100, step=10)
        st.info("Multiple selected traits are processed as separate single-trait analyses. No multi-trait selection index or joint multi-trait mating plan is generated.")
        st.warning("For new datasets, the current general engine provides a preliminary stability/calibration screen. It does not automatically apply the manuscript's 33-contrast max-T family to new data. Treat its component decisions as provisional unless the matching joint-inference analysis has also been completed.")
        if species == "Other (experimental)":
            st.warning("The Other profile is experimental. Confirm genotype coding, species-specific capability assumptions, and simulation parameters before interpreting results.")
        profile = {
            "H. cumingii": {"tag": "hcu", "h2_sim": 0.50, "levels": [0.0, 0.05, 0.15, 0.30, 0.50]},
            "Duroc pig": {"tag": "duroc", "h2_sim": 0.30, "levels": [0.0, 0.05, 0.15]},
            "Rice": {"tag": "rice", "h2_sim": 0.60, "levels": [0.0, 0.05, 0.15, 0.30, 0.50]},
            "Other (experimental)": {"tag": "custom", "h2_sim": 0.50, "levels": [0.0, 0.05, 0.15, 0.30, 0.50]},
        }[species]
        st.subheader("Analysis protocol")
        a, b, c = st.columns(3)
        a.metric("Development / test", "80% / 20%")
        b.metric("Repeated partitions", "20")
        c.metric("Positive partition threshold", "80%")
        st.caption("Bootstrap count is set to 10,000 for the existing marginal bootstrap interface. The standalone paper max-T reproducibility script is retained separately; it is not silently run by this UI.")
        calibrate = st.checkbox("Run conditional calibration for this dataset", value=False)
        if calibrate:
            st.warning("Calibration can be computationally intensive. The configured replicate count is 100 per target–scenario cell. This is not run during package checks.")
        st.caption("If calibration is not run and no compatible calibration file is supplied, negative component screens remain UNCALIBRATED.")
        allocate_available = bool(SESSION_PATHS.get("breeding_genotype") and SESSION_PATHS.get("sex"))
        allocate = st.checkbox("Enable single-trait mating allocation", value=False, disabled=not allocate_available or species != "H. cumingii")
        if not allocate_available:
            st.caption("Allocation is disabled until both a separate breeding-candidate genotype panel and an explicit sex-assignment CSV are supplied.")
        if species != "H. cumingii":
            st.caption("The current integrated allocation path is exposed only for the H. cumingii exploratory workflow.")
        if allocate:
            st.warning("The allocation output is exploratory and model-internal. It is not a claim of realised genetic gain or a validated multi-generation outcome.")
        if SESSION_PATHS.get("genotype_format") == "plink" and not SESSION_PATHS.get("pheno_for_geno"):
            st.error("The current PLINK loader requires a separate GCTA-format phenotype file. Upload it in Data Intake before proceeding.")
        config = {
            "geno": str(Path(genotype_path).resolve()),
            "pheno": str(Path(phenotype_path).resolve()),
            "breeding_geno": SESSION_PATHS.get("breeding_genotype"),
            "sex": SESSION_PATHS.get("sex"),
            "traits": traits,
            "out": str((PATHS["results"] / "genomic_analysis").resolve()),
            "cache": str(PATHS["cache"].resolve()),
            "tag": profile["tag"],
            "seed": int(seed),
            "test_frac": 0.20,
            "splits": 20,
            "boot": 10000,
            "min_n": int(min_n),
            "epi_kernel": "MULT_t",
            "posfrac_threshold": 0.80,
            "power_target": 0.80,
            "calibrate": bool(calibrate),
            "levels": profile["levels"],
            "calib_reps": 100,
            "h2_sim": profile["h2_sim"],
            "n_crosses": 50,
            "max_use_sire": 3,
            "max_use_dam": 3,
            "f_max": 0.0625,
            "allocate": bool(allocate),
            "multitrait": False,
            "manifest_only": False,
            "pheno_for_geno": SESSION_PATHS.get("pheno_for_geno"),
            "pheno_for_geno_trait": traits[0] if traits else None,
            "n_screen": 500,
            "off_per_cross": 5,
            "max_use_per_parent": 3,
            "inbreed_cap": 0.0625,
            "n_recommend": 50,
            "n_gametes": 200,
        }
        st.subheader("Generated configuration")
        st.json(config, expanded=False)
        config_path = PATHS["configs"] / "analysis_config.json"
        if st.button("Save configuration", use_container_width=True):
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            SESSION_PATHS["config"] = str(config_path)
            st.success(f"Configuration saved to {config_path.relative_to(ROOT)}")
        left, right = st.columns(2)
        with left:
            if st.button("Generate preflight manifest", type="primary", use_container_width=True):
                if not traits:
                    st.error("Select at least one numeric trait.")
                elif SESSION_PATHS.get("genotype_format") == "plink" and not SESSION_PATHS.get("pheno_for_geno"):
                    st.error("A GCTA-format phenotype file is required for the current PLINK loader.")
                else:
                    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
                    command = [sys.executable, str(ROOT / "run_adept.py"), "run", "--config", str(config_path), "--manifest-only"]
                    with st.spinner("Checking input availability and analysis capabilities..."):
                        code, output = run_command(command, ROOT, PATHS["logs"] / "preflight.log")
                    st.code(output[-12000:] if output else "No console output.")
                    if code == 0:
                        st.success("Preflight command completed. Review the manifest before a full run.")
                    else:
                        st.error(f"Preflight exited with code {code}.")
        with right:
            confirm = st.checkbox("I understand that a full analysis may use substantial CPU/GPU time.", key="confirm_full_run")
            if st.button("Run genomic analysis", use_container_width=True, disabled=not confirm):
                if not traits:
                    st.error("Select at least one numeric trait.")
                elif allocate and not allocate_available:
                    st.error("Allocation requires a separate breeding panel and explicit sex file.")
                elif SESSION_PATHS.get("genotype_format") == "plink" and not SESSION_PATHS.get("pheno_for_geno"):
                    st.error("A GCTA-format phenotype file is required for the current PLINK loader.")
                else:
                    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
                    command = [sys.executable, str(ROOT / "run_adept.py"), "run", "--config", str(config_path)]
                    with st.spinner("Running the existing genomic analysis engine. Please keep this session open..."):
                        code, output = run_command(command, ROOT, PATHS["logs"] / "genomic_analysis.log")
                    st.code(output[-16000:] if output else "No console output.")
                    if code == 0:
                        st.success("Genomic workflow finished. Open Run Center to inspect outputs.")
                    else:
                        st.error(f"Genomic workflow exited with code {code}. Review the log and manifest.")

elif page == "Advanced Results":
    st.markdown("Review archived manuscript inference and post-process completed SNP-pair validation results. No bootstrap, model fitting, or pair discovery is launched from this page.")
    tab_maxt, tab_pairs = st.tabs(["Joint max-T Reference", "SNP Pair Results"])

    with tab_maxt:
        st.subheader("Frozen 33-contrast joint max-T results")
        try:
            maxt_df, maxt_meta = load_frozen_maxT_results()
            m1, m2, m3 = st.columns(3)
            m1.metric("Contrasts", f"{len(maxt_df)}")
            m2.metric("Bootstrap replicates", f"{int(maxt_meta['replicates']):,}")
            m3.metric("95% max-T critical value", f"{float(maxt_meta['maxT_critical_95']):.4f}")
            species_options = sorted(maxt_df["species"].dropna().unique().tolist())
            selected_species = st.multiselect("Species", species_options, default=species_options, key="maxt_species_filter")
            view = maxt_df[maxt_df["species"].isin(selected_species)].copy()
            trait_options = sorted(view["trait"].dropna().unique().tolist())
            selected_traits = st.multiselect("Traits", trait_options, default=trait_options, key="maxt_trait_filter")
            view = view[view["trait"].isin(selected_traits)]
            show_cols = ["species", "trait", "contrast", "estimate", "simultaneous_95CI_low",
                         "simultaneous_95CI_high", "maxT_FWER_adjusted_p_two_sided",
                         "positive_increment_supported"]
            st.dataframe(view[show_cols], use_container_width=True, hide_index=True)
            st.download_button("Download frozen 33-contrast max-T CSV", maxt_df.to_csv(index=False).encode("utf-8"),
                               file_name="joint_maxT_33_contrasts.csv", mime="text/csv")
            with st.expander("Analysis metadata and scope"):
                st.json(maxt_meta)
            st.warning("These are frozen results from the original manuscript populations. They are not recalculated for your current project and must not be transferred to a new population. The final component-admission rule also requires a positive mean increment and at least 16/20 positive development partitions; this max-T table alone is not the complete admission decision.")
        except Exception as exc:
            st.error(f"Frozen max-T reference could not be loaded: {exc}")

    with tab_pairs:
        st.subheader("Import completed per-pair / per-fold evaluations")
        st.markdown("Upload the existing pair-level CSV from the completed five-fold evaluation. ADEPT only summarises the existing values; it does not nominate SNP pairs, refit REML models, rerun cross-validation, or calculate SNP-level significance.")
        pair_file = st.file_uploader("Per-pair / per-fold result CSV", type=["csv"], key="pair_per_fold_upload")
        if pair_file is not None:
            pair_input = save_upload(pair_file, PATHS["inputs"] / "pair_per_fold_results.csv")
            st.caption(f"Saved to {pair_input.relative_to(ROOT)}")
            try:
                raw_pairs = pd.read_csv(pair_input)
                st.write(f"Input records: {len(raw_pairs):,}")
                st.dataframe(raw_pairs.head(10), use_container_width=True, hide_index=True)
                if st.button("Summarise five-fold SNP-pair retention", type="primary", key="summarise_pairs"):
                    summary, formal, audit = summarise_pair_folds(raw_pairs)
                    pair_out = PATHS["results"] / "snp_pair_analysis"
                    pair_out.mkdir(parents=True, exist_ok=True)
                    summary_path = pair_out / "pair_retention_summary.csv"
                    formal_path = pair_out / "selected_pairs_5of5_interchromosomal.csv"
                    audit_path = pair_out / "pair_retention_audit.json"
                    summary.to_csv(summary_path, index=False)
                    formal.to_csv(formal_path, index=False)
                    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
                    SESSION_PATHS["pair_summary"] = str(summary_path)
                    SESSION_PATHS["pair_formal"] = str(formal_path)
                    SESSION_PATHS["pair_audit"] = str(audit_path)
                    st.success("Existing pair results summarised. No model fitting or candidate discovery was run.")
                    st.json(audit)
                    st.subheader("Five-of-five pair retention")
                    st.dataframe(summary, use_container_width=True, hide_index=True)
                    st.subheader("Interchromosomal MULT candidates pending the trait-level admission gate")
                    st.dataframe(formal, use_container_width=True, hide_index=True)
                    st.download_button("Download pair retention summary", summary.to_csv(index=False).encode("utf-8"),
                                        file_name="pair_retention_summary.csv", mime="text/csv")
                    st.download_button("Download interchromosomal MULT pairs", formal.to_csv(index=False).encode("utf-8"),
                                        file_name="selected_pairs_5of5_interchromosomal.csv", mime="text/csv")
            except Exception as exc:
                st.error(f"Pair result import or validation failed: {exc}")
        pair_summary_path = SESSION_PATHS.get("pair_summary")
        if pair_summary_path and Path(pair_summary_path).exists():
            st.divider()
            st.subheader("Previously processed pair results")
            ps = pd.read_csv(pair_summary_path)
            st.dataframe(ps, use_container_width=True, hide_index=True)
            st.download_button("Download saved pair summary", Path(pair_summary_path).read_bytes(),
                               file_name="pair_retention_summary.csv", mime="text/csv", key="download_saved_pairs")
            formal_path = SESSION_PATHS.get("pair_formal")
            if formal_path and Path(formal_path).exists():
                st.subheader("Saved interchromosomal MULT candidates pending the trait-level admission gate")
                st.dataframe(pd.read_csv(formal_path), use_container_width=True, hide_index=True)
        st.info("Interpretation: five-of-five retention is a predictive prioritisation criterion, not a SNP-level significance test or FDR-controlled discovery. Formal routing also requires the trait-level aggregate epistatic component to pass the separate ADEPT admission rule.")

elif page == "Run Center":
    st.markdown("Review outputs generated inside the current project workspace.")
    result_root = PATHS["results"]
    files = sorted([p for p in result_root.rglob("*") if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("No results are available yet. Run image phenotyping or generate a genomic preflight manifest first.")
    else:
        rows = [{"File": str(p.relative_to(PATHS["root"])), "Size (KB)": round(p.stat().st_size / 1024, 1), "Modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")} for p in files[:200]]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        selected = st.selectbox("Preview a result file", [str(p) for p in files if p.suffix.lower() in {".csv", ".json", ".txt", ".log"}] or [""])
        if selected:
            p = Path(selected)
            if p.suffix.lower() == ".csv":
                st.dataframe(pd.read_csv(p).head(200), use_container_width=True)
            elif p.suffix.lower() == ".json":
                st.json(json.loads(p.read_text(encoding="utf-8")))
            else:
                st.code(p.read_text(encoding="utf-8", errors="replace")[-20000:])
            st.download_button("Download selected file", p.read_bytes(), file_name=p.name)
    st.divider()
    st.subheader("English project report")
    if st.button("Generate English project report", type="primary", use_container_width=True):
        try:
            md_report, html_report = build_project_report(PATHS["root"])
            SESSION_PATHS["report_md"] = str(md_report)
            SESSION_PATHS["report_html"] = str(html_report)
            st.success("Report generated from existing workspace files. No analysis was rerun.")
        except Exception as exc:
            st.error(f"Report generation failed: {exc}")
    for key, label, mime in (("report_md", "Download Markdown report", "text/markdown"),
                             ("report_html", "Download HTML report", "text/html")):
        report_path = SESSION_PATHS.get(key)
        if report_path and Path(report_path).exists():
            st.download_button(label, Path(report_path).read_bytes(), file_name=Path(report_path).name,
                               mime=mime, key=f"{key}_download")

    log_files = sorted(PATHS["logs"].glob("*.log"))
    if log_files:
        st.subheader("Execution logs")
        for p in log_files:
            with st.expander(p.name):
                st.code(p.read_text(encoding="utf-8", errors="replace")[-12000:])

elif page == "Workflow Assistant":
    st.markdown("A lightweight, rule-based workflow assistant. It uses project state and documented software limits; it does not generate statistical results or modify analysis decisions.")
    prompt = st.text_input("Ask about the next step", placeholder="What do I need before running mating allocation?")
    if st.button("Ask ADEPT", type="primary") and prompt.strip():
        st.markdown(assistant_message(prompt, SESSION_PATHS))
    st.subheader("Quick guidance")
    qcols = st.columns(3)
    quick_questions = ["What files do I need to start?", "What is required for biological mating allocation?", "How do I add image-derived %PP?"]
    for col, q in zip(qcols, quick_questions):
        with col:
            if st.button(q, use_container_width=True):
                st.info(assistant_message(q, SESSION_PATHS))

elif page == "Documentation":
    st.markdown("### Project documentation")
    docs = [
        ("README", ROOT / "README.md"),
        ("System architecture", ROOT / "docs" / "SYSTEM_ARCHITECTURE.md"),
        ("Input contract", ROOT / "docs" / "INPUT_CONTRACT.md"),
        ("Image phenotyping", ROOT / "docs" / "IMAGE_PHENOTYPING.md"),
        ("Implementation status", ROOT / "docs" / "IMPLEMENTATION_STATUS.md"),
        ("Statistical protocol", ROOT / "docs" / "STATISTICAL_PROTOCOL.md"),
        ("Research results and pair processing", ROOT / "docs" / "ADVANCED_RESULTS.md"),
        ("GitHub update guide", ROOT / "docs" / "GITHUB_UPDATE.md"),
        ("Build verification", ROOT / "docs" / "BUILD_VERIFICATION.md"),
    ]
    for label, path in docs:
        if path.exists():
            with st.expander(label):
                st.markdown(path.read_text(encoding="utf-8", errors="replace"))
    st.warning("ADEPT 2.0 is an initial integrated research-software release. See Implementation Status for explicit boundaries and workflows that remain optional or dataset-dependent.")

st.divider()
st.caption("ADEPT 2.0 · English-language research software · Local processing only · Study data remain in the project workspace")
