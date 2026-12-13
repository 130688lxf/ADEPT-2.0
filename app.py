#!/usr/bin/env python3
"""ADEPT 2.0 English research-software workspace."""
from __future__ import annotations

import base64
import gzip
import html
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
ASSET_DIR = ROOT / "assets" / "images"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def asset_path(name: str) -> Path:
    return ASSET_DIR / name


def image_data_uri(name: str) -> str:
    path = asset_path(name)
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    suffix = path.suffix.lower()
    mime = "image/webp" if suffix == ".webp" else ("image/svg+xml" if suffix == ".svg" else "image/png")
    return f"data:{mime};base64,{encoded}"


def illustration_data_uri(name: str) -> str:
    path = ROOT / "assets" / "illustrations" / name
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def render_hero(eyebrow: str, title: str, subtitle: str, tags: tuple[str, ...] = ()) -> None:
    shell_uri = image_data_uri("user_purple_nacre_shell.png")
    tag_html = "".join(f"<span class='adept-chip'>{html.escape(tag)}</span>" for tag in tags)
    shell_html = (
        f"<div class='adept-hero-media'><img src='{shell_uri}' alt='User-provided purple nacre mussel shell' /></div>"
        if shell_uri else ""
    )
    st.markdown(
        f"""<section class='adept-hero'>
          <div class='adept-hero-glow'></div>
          <div class='adept-hero-copy'>
            <div class='adept-hero-eyebrow'>{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
            <div class='adept-chip-row'>{tag_html}</div>
          </div>
          {shell_html}
          <div class='adept-hero-mark'>PEARL BIOTECH <span>·</span> GENOMIC DECISIONS</div>
        </section>""",
        unsafe_allow_html=True,
    )


def render_page_header(title: str, eyebrow: str, subtitle: str, step: str) -> None:
    st.markdown(
        f"""<div class='adept-pagehead'>
          <div><div class='adept-page-eyebrow'>{html.escape(step)}  /  {html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>
          <div class='adept-page-mark'>ADEPT <b>2.0</b><span>RESEARCH WORKSPACE</span></div>
        </div>""",
        unsafe_allow_html=True,
    )

st.set_page_config(
    page_title="ADEPT 2.0 | Genomic Breeding Agent",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
      --adept-ink: #18233f;
      --adept-muted: #69758e;
      --adept-purple: #7658cf;
      --adept-purple-dark: #5039a5;
      --adept-blue: #3f83d8;
      --adept-teal: #2d9b9a;
      --adept-line: #e3e5f2;
      --adept-paper: #f6f7fc;
    }
    .stApp { background: radial-gradient(circle at 86% 4%, rgba(178,159,238,.15), transparent 25%), linear-gradient(180deg,#f8f9fe 0%,#f1f3fb 100%); color:var(--adept-ink); }
    [data-testid="stAppViewContainer"] > .main { background:transparent; }
    .block-container { padding-top:1.25rem; padding-bottom:3rem; max-width:1580px; }
    [data-testid="stHeader"] { background:rgba(248,249,254,.88); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#171b43 0%,#25285b 58%,#3a2f72 100%); border-right:1px solid rgba(255,255,255,.12); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#c4c8e3; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#aeb5d7; }
    [data-testid="stSidebar"] .stRadio > label { color:#b7bee0; font-size:.68rem; letter-spacing:.15em; text-transform:uppercase; font-weight:800; }
    [data-testid="stSidebar"] div[role="radiogroup"] { gap:.32rem; }
    [data-testid="stSidebar"] div[role="radiogroup"] label { border:1px solid transparent; border-radius:12px; padding:.58rem .72rem; color:#e7e9fa; transition:all .18s ease; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:rgba(255,255,255,.10); border-color:rgba(255,255,255,.12); transform:translateX(2px); }
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] { background:linear-gradient(100deg,rgba(132,105,225,.42),rgba(83,117,216,.24)); border-color:rgba(210,201,255,.24); }
    .adept-sidebar-kicker { color:#b6bde0; font-size:.65rem; letter-spacing:.17em; text-transform:uppercase; font-weight:850; }
    .adept-sidebar-title { color:#fff; font-size:1.55rem; font-weight:900; letter-spacing:-.045em; margin-top:-.2rem; }
    .adept-sidebar-title span { color:#c5b4ff; }
    .adept-sidebar-rule { height:1px; background:linear-gradient(90deg,rgba(203,194,255,.55),transparent); margin:.8rem 0 1rem; }
    .adept-hero { position:relative; isolation:isolate; overflow:hidden; min-height:300px; display:flex; align-items:center; justify-content:space-between; gap:1.4rem; padding:2.15rem 2.45rem; border-radius:25px; background:radial-gradient(circle at 78% 48%,rgba(148,117,222,.30),transparent 32%),linear-gradient(118deg,#151d49 0%,#253b78 48%,#574486 100%); border:1px solid rgba(255,255,255,.55); box-shadow:0 18px 48px rgba(34,38,91,.17); color:#fff; animation:adeptRise .55s ease both; }
    .adept-hero:after { content:''; position:absolute; inset:auto -8% -72% 30%; height:250px; border-radius:50%; border:1px solid rgba(220,211,255,.16); box-shadow:0 0 0 24px rgba(220,211,255,.035),0 0 0 52px rgba(220,211,255,.025); z-index:-1; }
    .adept-hero-glow { position:absolute; width:310px; height:310px; right:18%; top:-205px; border-radius:50%; background:rgba(189,170,255,.15); filter:blur(28px); z-index:-1; }
    .adept-hero-copy { max-width:650px; flex:1 1 58%; position:relative; z-index:2; }
    .adept-hero-eyebrow { color:#c8baff; font-size:.7rem; font-weight:850; letter-spacing:.19em; text-transform:uppercase; margin-bottom:.85rem; }
    .adept-hero h1 { color:#fff!important; font-size:clamp(2.0rem,4vw,3.3rem); line-height:1.04; letter-spacing:-.05em; margin:0 0 .8rem; font-weight:900; }
    .adept-hero p { color:rgba(247,247,255,.88); font-size:.98rem; line-height:1.65; max-width:600px; margin:0; }
    .adept-hero-media { flex:0 1 39%; min-width:210px; display:flex; justify-content:center; align-items:center; position:relative; z-index:2; }
    .adept-hero-media img { display:block; width:auto; height:auto; max-width:100%; max-height:265px; object-fit:contain; object-position:center; filter:drop-shadow(0 16px 22px rgba(5,8,31,.30)); animation:adeptFloat 6s ease-in-out infinite; }
    .adept-chip-row { display:flex; flex-wrap:wrap; gap:.48rem; margin-top:1.25rem; }
    .adept-chip { display:inline-flex; border:1px solid rgba(222,216,255,.35); background:rgba(255,255,255,.10); color:#f3f0ff; border-radius:999px; padding:.34rem .72rem; font-size:.69rem; letter-spacing:.045em; backdrop-filter:blur(8px); }
    .adept-hero-mark { position:absolute; right:1.6rem; bottom:.8rem; color:rgba(255,255,255,.52); font-size:.56rem; letter-spacing:.19em; font-weight:850; }
    .adept-hero-mark span { color:#c6b6ff; }
    .adept-pagehead { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:1.05rem 1.35rem; margin:.15rem 0 1.25rem; border:1px solid #e3e5f2; border-radius:18px; background:linear-gradient(110deg,rgba(255,255,255,.98),rgba(244,243,253,.95)); box-shadow:0 8px 24px rgba(37,43,91,.055); }
    .adept-page-eyebrow { color:#7658cf; font-size:.66rem; font-weight:900; letter-spacing:.15em; text-transform:uppercase; margin-bottom:.28rem; }
    .adept-pagehead h1 { color:#18233f; margin:0; font-size:1.75rem; letter-spacing:-.04em; }
    .adept-pagehead p { color:#69758e; margin:.24rem 0 0; font-size:.88rem; }
    .adept-page-mark { color:#66718d; border-left:1px solid #e0e1ef; padding-left:1.1rem; font-size:.78rem; font-weight:900; letter-spacing:.11em; white-space:nowrap; }
    .adept-page-mark b { color:#7658cf; }
    .adept-page-mark span { display:block; color:#9ca4ba; font-size:.52rem; letter-spacing:.15em; margin-top:.2rem; }
    .adept-section-label { color:#7658cf; font-size:.66rem; font-weight:900; letter-spacing:.16em; text-transform:uppercase; margin:1.05rem 0 .4rem; }
    .adept-card-title { color:#202a4b; font-size:1.02rem; font-weight:850; letter-spacing:-.025em; }
    .adept-card-copy { color:#69758e; font-size:.81rem; line-height:1.55; }
    .adept-image-caption { color:#7c86a0; font-size:.7rem; margin-top:.25rem; }
    .adept-mini-label { color:#8790a7; font-size:.62rem; font-weight:850; letter-spacing:.13em; text-transform:uppercase; }
    .adept-upload-heading { display:flex; align-items:center; gap:.65rem; color:#202a4b; font-weight:850; font-size:1rem; margin-bottom:.25rem; }
    .adept-upload-icon { width:34px; height:34px; display:inline-flex; align-items:center; justify-content:center; border-radius:11px; color:#fff; background:linear-gradient(135deg,#7d65d7,#4c87d8); box-shadow:0 6px 15px rgba(104,91,202,.20); font-size:1rem; }
    .adept-help { border:1px solid #e5e2f5; background:linear-gradient(100deg,#faf9ff,#f4f7ff); border-radius:13px; padding:.72rem .9rem; color:#65718c; font-size:.78rem; line-height:1.55; margin:.35rem 0 .7rem; }
    .adept-status-row { display:flex; flex-wrap:wrap; gap:.45rem; margin:.5rem 0 .8rem; }
    .adept-status { display:inline-flex; align-items:center; gap:.35rem; border:1px solid #e3e6f2; background:#fff; color:#68738d; padding:.32rem .6rem; border-radius:999px; font-size:.69rem; font-weight:750; }
    .adept-status-dot { width:7px; height:7px; border-radius:50%; background:#aab2c6; }
    .adept-status-dot.ready { background:#2aa886; box-shadow:0 0 0 3px rgba(42,168,134,.12); }
    .adept-species-card { min-height:174px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; gap:.25rem; padding:.75rem .5rem; border:1px solid #e5e6f2; border-radius:17px; background:linear-gradient(145deg,rgba(255,255,255,.98),rgba(247,247,253,.96)); box-shadow:0 7px 20px rgba(37,43,91,.035); transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease; }
    .adept-species-card:hover { transform:translateY(-4px); border-color:#c9c0f1; box-shadow:0 13px 26px rgba(72,59,143,.10); }
    .adept-species-card img { width:auto; height:auto; max-width:118px; max-height:94px; object-fit:contain; }
    .adept-module-art { display:flex; align-items:center; justify-content:center; height:104px; margin:.15rem 0 .55rem; }
    .adept-module-art img { width:auto; height:auto; max-width:138px; max-height:100px; object-fit:contain; }
    .adept-species-name { color:#263052; font-size:.84rem; font-weight:850; }
    .adept-species-sub { color:#8991a7; font-size:.68rem; }
    [data-testid="stMetric"] { background:rgba(255,255,255,.94); border:1px solid #e3e5f2; padding:.82rem .95rem; border-radius:15px; box-shadow:0 5px 16px rgba(37,43,91,.045); }
    [data-testid="stMetricLabel"] { color:#77819a; font-size:.73rem; }
    [data-testid="stMetricValue"] { color:#28345b; font-weight:900; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:rgba(255,255,255,.88); border:1px solid #e3e5f2; border-radius:17px; box-shadow:0 7px 22px rgba(37,43,91,.045); transition:border-color .18s ease,box-shadow .18s ease; }
    [data-testid="stVerticalBlockBorderWrapper"]:hover { border-color:#d3c9f4; box-shadow:0 10px 25px rgba(72,59,143,.075); }
    div[data-testid="stFileUploader"] { background:linear-gradient(135deg,#fbfaff,#f5f8ff); border:1.5px dashed #bdb4e8; border-radius:15px; padding:.6rem .7rem; transition:all .18s ease; }
    div[data-testid="stFileUploader"]:hover { border-color:#8067d6; background:#f7f5ff; box-shadow:0 0 0 3px rgba(118,88,207,.07); }
    div[data-testid="stFileUploader"] section { background:transparent; }
    div[data-testid="stFileUploader"] button { border-radius:10px; background:#fff; border:1px solid #dedcf0; color:#5b4aab; font-weight:750; }
    .stButton > button,.stDownloadButton > button,.stFormSubmitButton > button { border-radius:12px; min-height:2.55rem; font-weight:800; letter-spacing:.005em; border:1px solid #d9dcef; background:linear-gradient(180deg,#fff,#f7f8fd); color:#394365; box-shadow:0 4px 11px rgba(37,43,91,.045); transition:transform .16s ease,box-shadow .16s ease,border-color .16s ease,filter .16s ease; }
    .stButton > button[kind="primary"],.stFormSubmitButton > button[kind="primary"] { background:linear-gradient(110deg,#7054c7 0%,#547bd7 100%); border:0; color:#fff; box-shadow:0 8px 18px rgba(98,83,194,.24); }
    .stButton > button:hover,.stDownloadButton > button:hover,.stFormSubmitButton > button:hover { border-color:#a99be0; color:#5945b0; transform:translateY(-2px); box-shadow:0 9px 19px rgba(64,60,126,.12); }
    .stButton > button[kind="primary"]:hover,.stFormSubmitButton > button[kind="primary"]:hover { color:#fff; filter:brightness(1.06); box-shadow:0 11px 22px rgba(98,83,194,.30); }
    .stButton > button:active,.stDownloadButton > button:active { transform:translateY(0) scale(.99); }
    .stTabs [data-baseweb="tab-list"] { gap:.45rem; background:#eeeff8; border:1px solid #e1e2f0; border-radius:14px; padding:.32rem; }
    .stTabs [data-baseweb="tab"] { height:2.65rem; border-radius:10px; color:#68728d; font-weight:800; padding:0 1rem; }
    .stTabs [aria-selected="true"] { background:linear-gradient(110deg,#7658cf,#557bd5)!important; color:#fff!important; box-shadow:0 5px 13px rgba(91,77,177,.19); }
    .stTabs [data-baseweb="tab-highlight"] { background:transparent; }
    div[data-testid="stDataFrame"] { border:1px solid #e1e4f0; border-radius:13px; overflow:hidden; }
    div[data-testid="stAlert"] { border-radius:13px; border:1px solid rgba(130,126,190,.12); }
    .adept-step-number { color:#7658cf; font-size:1.45rem; font-weight:900; letter-spacing:-.05em; }
    .adept-flow-line { height:3px; background:linear-gradient(90deg,#7e67d7,#68a8dc,#5eb8a8); border-radius:99px; overflow:hidden; position:relative; }
    .adept-flow-line:after { content:''; display:block; width:28%; height:100%; background:rgba(255,255,255,.85); filter:blur(2px); animation:adeptScan 3.5s ease-in-out infinite; }
    @keyframes adeptRise { from {opacity:0;transform:translateY(9px)} to {opacity:1;transform:translateY(0)} }
    @keyframes adeptFloat { 0%,100% {transform:translateY(0)} 50% {transform:translateY(-5px)} }
    @keyframes adeptScan { 0% {transform:translateX(-110%)} 100% {transform:translateX(420%)} }
    @media (prefers-reduced-motion:reduce) { *,*:before,*:after {animation:none!important;transition:none!important;scroll-behavior:auto!important;} }
    @media (max-width:900px) { .adept-hero {min-height:250px;padding:1.35rem;gap:.4rem;} .adept-hero-media {flex-basis:34%;min-width:120px;} .adept-hero-media img {max-height:190px;} .adept-hero-mark,.adept-page-mark {display:none;} .adept-pagehead {padding:1rem;} }
    @media (max-width:600px) { .adept-hero {align-items:flex-start;} .adept-hero-media {display:none;} .adept-hero-copy {max-width:100%;} }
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


def genotype_input_exists(paths: dict) -> bool:
    genotype = paths.get("genotype")
    if not genotype:
        return False
    if paths.get("genotype_format") == "plink":
        prefix = Path(genotype)
        return all(Path(f"{prefix}{suffix}").is_file() for suffix in (".bed", ".bim", ".fam"))
    return Path(genotype).is_file()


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


def set_page(page_name: str) -> None:
    st.session_state["page_nav"] = page_name


# Sidebar and project workspace
with st.sidebar:
    shell_logo = asset_path("user_purple_nacre_shell.png")
    if shell_logo.exists():
        st.image(str(shell_logo), width=145)
    st.markdown("<div class='adept-sidebar-kicker'>PEARL BIOTECH · GENOMICS</div>", unsafe_allow_html=True)
    st.markdown("<div class='adept-sidebar-title'>ADEPT <span>2.0</span></div>", unsafe_allow_html=True)
    st.caption(f"{VERSION} · English research workspace")
    st.markdown("<div class='adept-sidebar-rule'></div>", unsafe_allow_html=True)
    project_name = st.text_input("Project name", value=st.session_state.get("project_name", "My_Breeding_Project"))
    st.session_state["project_name"] = project_name
    PATHS = project_paths(project_name)
    st.caption(f"Workspace: `{PATHS['root'].relative_to(ROOT)}`")
    page = st.radio(
        "Navigation",
        ["Overview", "Data Intake", "Image Phenotyping", "Genomic Workflow", "Advanced Results", "Run Center", "Workflow Assistant", "Documentation"],
        label_visibility="collapsed",
        key="page_nav",
    )

SESSION_PATHS = load_session_paths()

# Page identity and visual header
PAGE_META = {
    "Overview": ("00", "PLATFORM OVERVIEW", "A connected workspace for pearl-trait phenotyping, genomic evaluation, and breeding decisions."),
    "Data Intake": ("01", "DATA FOUNDATION", "Bring phenotype, genotype, family, and candidate records into one traceable project."),
    "Image Phenotyping": ("02", "IMAGE-BASED PHENOTYPING", "Turn shell images into quality-controlled image-derived phenotype measurements."),
    "Genomic Workflow": ("03", "GENOMIC EVALUATION", "Configure trait-wise analyses while keeping the statistical scope explicit."),
    "Advanced Results": ("04", "ADVANCED RESULTS", "Review frozen joint-inference outputs and completed SNP-pair validation records."),
    "Run Center": ("05", "RESULTS & REPORTING", "Track project outputs, inspect execution logs, and export an English project report."),
    "Workflow Assistant": ("06", "WORKFLOW GUIDANCE", "Get context-aware guidance based on the files and capabilities available in this project."),
    "Documentation": ("07", "REFERENCE LIBRARY", "Review the input contract, statistical protocol, and implementation boundaries."),
}
step_no, eyebrow, subtitle = PAGE_META[page]
if page == "Overview":
    render_hero(
        "INTELLIGENT GENOMIC BREEDING DECISION SUPPORT",
        "From pearl phenotype to breeding insight.",
        "An integrated research workspace connecting shell-image phenotyping, genomic evaluation, SNP-pair review, and traceable single-trait mating workflows.",
        ("IMAGE PHENOTYPING", "GENOMIC EVALUATION", "BREEDING DECISIONS"),
    )
else:
    render_page_header(page, eyebrow, subtitle, step_no)

if page == "Overview":
    action_cols = st.columns([1.15, 1.15, 3.7])
    with action_cols[0]:
        st.button("Start with Data Intake", type="primary", icon=":material/cloud_upload:", width="stretch", on_click=set_page, args=("Data Intake",))
    with action_cols[1]:
        st.button("Open Image Phenotyping", icon=":material/image_search:", width="stretch", on_click=set_page, args=("Image Phenotyping",))
    st.markdown("<div class='adept-flow-line'></div>", unsafe_allow_html=True)

    st.markdown("<div class='adept-section-label'>PROJECT READINESS</div>", unsafe_allow_html=True)
    readiness = [
        ("Phenotype table", "Ready" if SESSION_PATHS.get("phenotype") else "Awaiting upload"),
        ("Genotype panel", "Ready" if SESSION_PATHS.get("genotype") else "Awaiting upload"),
        ("Full checkpoint", "Ready" if SESSION_PATHS.get("checkpoint") else "Not supplied"),
        ("Breeding inputs", "Ready" if SESSION_PATHS.get("breeding_genotype") and SESSION_PATHS.get("sex") else "Optional"),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, readiness):
        with col:
            st.metric(label, value)

    st.markdown("<div class='adept-section-label'>CORE ANALYSIS MODULES</div>", unsafe_allow_html=True)
    feature_data = [
        ("Data Intake", "upload.svg", "Import phenotype, genotype and candidate files.", "Open data intake", "Data foundation", "Data Intake"),
        ("Image Phenotyping", "user_purple_nacre_shell.png", "Segment shell images and derive %PP.", "Open image analysis", "Image-based phenotyping", "Image Phenotyping"),
        ("Genomic Workflow", "dna.svg", "Evaluate trait-wise additive, dominance and epistatic components.", "Configure workflow", "Genomic evaluation", "Genomic Workflow"),
        ("Mating Engine", "pig.svg", "Review evidence and supported single-trait allocation.", "Review mating", "Breeding decisions", "Genomic Workflow"),
        ("Results & Reporting", "report.svg", "Inspect existing outputs and export a project report.", "View results", "Research reporting", "Run Center"),
    ]
    feature_cols = st.columns(5, gap="small")
    for col, item in zip(feature_cols, feature_data):
        title, image_name, desc, button_label, tag, target = item
        with col:
            with st.container(border=True):
                if image_name.endswith(".svg"):
                    art_uri = illustration_data_uri(image_name)
                    st.markdown(f"<div class='adept-module-art'><img src='{art_uri}' alt='{html.escape(title)} illustration'/></div>", unsafe_allow_html=True)
                else:
                    image_file = asset_path(image_name)
                    if image_file.exists():
                        st.image(str(image_file), width=135)
                st.markdown(f"<div class='adept-mini-label'>{html.escape(tag)}</div><div class='adept-card-title'>{html.escape(title)}</div><div class='adept-card-copy'>{html.escape(desc)}</div>", unsafe_allow_html=True)
                st.button(button_label, key=f"overview_{title.lower().replace(' ', '_')}", width="stretch", on_click=set_page, args=(target,))

    st.markdown("<div class='adept-section-label'>SPECIES & RESEARCH CONTEXT</div>", unsafe_allow_html=True)
    species_cols = st.columns(4, gap="medium")
    species_cards = [
        ("user_purple_nacre_shell.png", "<i>H. cumingii</i>", "Triangle sail mussel · pearl traits", "photo"),
        ("pig.svg", "Duroc pig", "Porcine genomic dataset", "svg"),
        ("rice.svg", "Rice", "<i>Oryza sativa</i> dataset", "svg"),
        ("cattle.svg", "Cattle illustration", "Decorative livestock reference", "svg"),
    ]
    for col, (image_name, label, caption, kind) in zip(species_cols, species_cards):
        with col:
            image_file = asset_path(image_name) if kind == "photo" else ROOT / "assets" / "illustrations" / image_name
            image_uri = image_data_uri(image_name) if kind == "photo" else illustration_data_uri(image_name)
            if image_file.exists():
                st.markdown(f"<div class='adept-species-card'><img src='{image_uri}' alt='{html.escape(label)} illustration'/><div class='adept-species-name'>{label}</div><div class='adept-species-sub'>{caption}</div></div>", unsafe_allow_html=True)

    st.caption("Illustrations are decorative interface elements. The cattle illustration does not indicate an implemented cattle-specific analysis workflow.")
    st.markdown("<div class='adept-section-label'>RECOMMENDED WORKFLOW</div>", unsafe_allow_html=True)
    steps = [
        ("01", "Import data", "Upload phenotype and genotype files."),
        ("02", "Validate inputs", "Check identifiers, traits and file structure."),
        ("03", "Image analysis", "Optionally derive shell-image %PP."),
        ("04", "Genomic evaluation", "Configure trait-wise analyses."),
        ("05", "Review decisions", "Inspect existing SNP-pair and mating outputs."),
        ("06", "Export report", "Generate an English project report."),
    ]
    step_cols = st.columns(6, gap="small")
    for col, (number, title, desc) in zip(step_cols, steps):
        with col:
            with st.container(border=True):
                st.markdown(f"<div class='adept-step-number'>{number}</div><div class='adept-card-title'>{html.escape(title)}</div><div class='adept-card-copy'>{html.escape(desc)}</div>", unsafe_allow_html=True)
    bio_left, bio_right = st.columns([1.35, 1])
    with bio_left:
        st.markdown("<div class='adept-section-label'>STUDY ORGANISM</div>", unsafe_allow_html=True)
        st.subheader("Triangle sail mussel · *Hyriopsis cumingii*")
        st.write("The purple nacre shell and pearl-insertion photographs shown in ADEPT were supplied by the project team. They are used only as interface imagery and are not analysis inputs, model predictions, or scientific evidence.")
    with bio_right:
        composite = asset_path("user_mussel_pearl_composite.png")
        if composite.exists():
            st.image(str(composite), caption="User-provided mussel and pearl reference photograph", width=310)
    st.info("ADEPT is an initial integrated research-software release. Review Implementation Status before interpreting outputs for a new population.")

elif page == "Data Intake":
    intro_left, intro_right = st.columns([1.65, 1])
    with intro_left:
        st.markdown("<div class='adept-section-label'>STEP 01 · DATA FOUNDATION</div>", unsafe_allow_html=True)
        st.subheader("Build a clean, traceable dataset")
        st.markdown("Import your phenotype and genotype files, then add optional breeding-candidate inputs. ADEPT keeps each input type separate and checks identifiers before analysis.")
        st.markdown("<div class='adept-help'><b>Recommended order:</b> 1) Phenotype table → 2) Reference genotype panel → 3) Optional breeding inputs → 4) Input validation. Uploaded files remain in this local project workspace.</div>", unsafe_allow_html=True)
    with intro_right:
        shell = asset_path("user_purple_nacre_shell.png")
        if shell.exists():
            st.image(str(shell), caption="User-provided purple nacre shell · shown without cropping", width=300)

    phenotype_tab, genotype_tab, breeding_tab, validate_tab = st.tabs([
        "01 · Phenotype", "02 · Genotype", "03 · Breeding inputs", "04 · Validate data"
    ])

    with phenotype_tab:
        st.markdown("<div class='adept-upload-heading'><span class='adept-upload-icon'>▤</span>Phenotype table</div>", unsafe_allow_html=True)
        st.markdown("<div class='adept-card-copy'>Upload one CSV file. The first column must contain unique individual IDs; remaining columns should contain numeric trait values.</div>", unsafe_allow_html=True)
        st.download_button("Download phenotype CSV template", (ROOT / "examples" / "phenotype_template.csv.example").read_bytes(), file_name="phenotype_template.csv", mime="text/csv", icon=":material/download:")
        with st.container(border=True):
            phenotype_file = st.file_uploader("Drop your phenotype CSV here or browse files", type=["csv"], key="phenotype_upload", help="Required: a header row, one ID column, and at least one numeric trait column.")
            st.caption("Accepted format: .csv · Required columns: individual ID + one or more numeric traits")
        if phenotype_file is not None:
            p = save_upload(phenotype_file, PATHS["inputs"] / "phenotypes.csv")
            SESSION_PATHS["phenotype"] = str(p)
            try:
                preview_df, id_col, traits = read_phenotypes(p)
                st.success(f"Phenotype table saved · {len(preview_df):,} records · {len(traits)} numeric traits detected")
                st.dataframe(preview_df.head(8), width="stretch", hide_index=True)
                if preview_df[id_col].duplicated().any():
                    st.error("Duplicate individual IDs detected. Resolve duplicates before proceeding.")
            except Exception as exc:
                st.error(f"Phenotype table check failed: {exc}")
        elif SESSION_PATHS.get("phenotype") and Path(SESSION_PATHS["phenotype"]).exists():
            st.success(f"Current phenotype input: {Path(SESSION_PATHS['phenotype']).name}")

    with genotype_tab:
        st.markdown("<div class='adept-upload-heading'><span class='adept-upload-icon'>⌘</span>Reference genotype panel</div>", unsafe_allow_html=True)
        st.markdown("<div class='adept-card-copy'>Select one supported input format. VCF and PLINK inputs are stored in the project workspace; sample IDs are checked against the phenotype table in the validation tab.</div>", unsafe_allow_html=True)
        geno_mode = st.radio("Genotype format", ["VCF / VCF.GZ", "PLINK BED/BIM/FAM"], horizontal=True, key="reference_genotype_format")
        if geno_mode == "VCF / VCF.GZ":
            with st.container(border=True):
                genotype_file = st.file_uploader("Upload reference phased VCF", type=["vcf", "gz"], key="reference_vcf_upload", help="Use a VCF or compressed VCF.GZ file with sample IDs in the #CHROM header.")
                st.caption("Accepted formats: .vcf, .vcf.gz")
            if genotype_file is not None:
                p = save_upload(genotype_file, PATHS["inputs"] / genotype_file.name)
                SESSION_PATHS["genotype"] = str(p)
                SESSION_PATHS["genotype_format"] = "vcf"
                st.success(f"Reference genotype panel saved: {p.name}")
        else:
            st.markdown("<div class='adept-help'>PLINK requires all three files from the same dataset: BED + BIM + FAM. Upload all three to activate this input.</div>", unsafe_allow_html=True)
            with st.container(border=True):
                p1, p2, p3 = st.columns(3)
                bed = p1.file_uploader("BED file", type=["bed"], key="plink_bed")
                bim = p2.file_uploader("BIM file", type=["bim"], key="plink_bim")
                fam = p3.file_uploader("FAM file", type=["fam"], key="plink_fam")
                if bed and bim and fam:
                    plink_dir = PATHS["inputs"] / "plink_reference"
                    plink_dir.mkdir(parents=True, exist_ok=True)
                    save_upload(bed, plink_dir / "reference.bed")
                    save_upload(bim, plink_dir / "reference.bim")
                    fam_path = save_upload(fam, plink_dir / "reference.fam")
                    SESSION_PATHS["genotype"] = str(plink_dir / "reference")
                    SESSION_PATHS["genotype_format"] = "plink"
                    SESSION_PATHS["plink_fam"] = str(fam_path)
                    st.success("Complete PLINK BED/BIM/FAM set saved.")
                else:
                    st.caption("Waiting for all three PLINK files.")
                pheno_for_geno = st.file_uploader("GCTA-format phenotype file (required by the current PLINK loader)", type=["phe", "txt"], key="plink_pheno")
                if pheno_for_geno is not None:
                    p = save_upload(pheno_for_geno, PATHS["inputs"] / pheno_for_geno.name)
                    SESSION_PATHS["pheno_for_geno"] = str(p)
                    st.success("GCTA-format phenotype file saved.")
        if SESSION_PATHS.get("genotype"):
            st.caption(f"Current genotype input: {SESSION_PATHS['genotype_format'].upper()} · {Path(SESSION_PATHS['genotype']).name}")

    with breeding_tab:
        st.markdown("<div class='adept-upload-heading'><span class='adept-upload-icon'>⚭</span>Optional breeding-candidate inputs</div>", unsafe_allow_html=True)
        st.markdown("<div class='adept-card-copy'>These files are separate from the reference panel. Biological mating allocation remains disabled until both a candidate genotype panel and an explicit sex-assignment table are supplied.</div>", unsafe_allow_html=True)
        with st.container(border=True):
            candidate_col, sex_col = st.columns(2)
            with candidate_col:
                breeding_file = st.file_uploader("Candidate phased VCF", type=["vcf", "gz"], key="breeding_vcf_upload")
                if breeding_file is not None:
                    p = save_upload(breeding_file, PATHS["inputs"] / breeding_file.name)
                    SESSION_PATHS["breeding_genotype"] = str(p)
                    st.success(f"Candidate panel saved: {p.name}")
            with sex_col:
                st.download_button("Download sex-assignment template", (ROOT / "examples" / "sex_assignment_template.csv.example").read_bytes(), file_name="candidate_sex_template.csv", mime="text/csv", icon=":material/download:")
                sex_file = st.file_uploader("Candidate sex assignments (CSV)", type=["csv"], key="sex_upload")
                if sex_file is not None:
                    p = save_upload(sex_file, PATHS["inputs"] / "candidate_sex.csv")
                    SESSION_PATHS["sex"] = str(p)
                    st.success("Sex-assignment table saved.")
        st.markdown("<div class='adept-mini-label'>OPTIONAL FAMILY VALIDATION INPUT</div>", unsafe_allow_html=True)
        f1_file = st.file_uploader("Independent F1 family phenotype table (CSV)", type=["csv"], key="f1_upload")
        if f1_file is not None:
            p = save_upload(f1_file, PATHS["inputs"] / "f1_family_phenotypes.csv")
            SESSION_PATHS["f1_pheno"] = str(p)
            st.success("F1 family phenotype table saved.")
        if SESSION_PATHS.get("breeding_genotype") and SESSION_PATHS.get("sex"):
            st.success("Candidate genotype panel and sex assignments are both available.")
        else:
            st.info("Mating allocation inputs are incomplete. This is optional for genomic evaluation.")

    with validate_tab:
        st.markdown("<div class='adept-upload-heading'><span class='adept-upload-icon'>✓</span>Input validation and sample matching</div>", unsafe_allow_html=True)
        st.markdown("<div class='adept-card-copy'>Review the detected data structure and exact identifier overlap before opening Genomic Workflow.</div>", unsafe_allow_html=True)
        pheno_path = SESSION_PATHS.get("phenotype")
        geno_path = SESSION_PATHS.get("genotype")
        if pheno_path and Path(pheno_path).exists():
            try:
                pheno_df, id_col, traits = read_phenotypes(Path(pheno_path))
                c1, c2, c3 = st.columns(3)
                c1.metric("Phenotype records", f"{len(pheno_df):,}")
                c2.metric("Numeric traits", f"{len(traits):,}")
                c3.metric("Unique IDs", f"{pheno_df[id_col].nunique():,}")
                if pheno_df[id_col].duplicated().any():
                    st.error("Duplicate individual IDs detected in the phenotype table.")
                elif not traits:
                    st.warning("No numeric trait columns were detected after the first ID column.")
                else:
                    st.success("Phenotype table structure is ready for genotype matching.")
                with st.expander("Preview phenotype records"):
                    st.dataframe(pheno_df.head(10), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Phenotype table check failed: {exc}")
        else:
            st.info("Upload a phenotype table in the first tab to begin validation.")
        if geno_path and genotype_input_exists(SESSION_PATHS):
            try:
                if SESSION_PATHS.get("genotype_format") == "vcf":
                    ids = read_vcf_sample_ids(Path(geno_path))
                else:
                    ids = read_plink_sample_ids(Path(SESSION_PATHS["plink_fam"]))
                st.metric("Genotype sample IDs detected", f"{len(ids):,}")
                if pheno_path and ids:
                    df, id_col, _ = read_phenotypes(Path(pheno_path))
                    pids = set(df[id_col].astype(str))
                    gids = set(map(str, ids))
                    overlap = len(pids & gids)
                    unmatched_pheno = len(pids - gids)
                    unmatched_geno = len(gids - pids)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Exact ID overlap", f"{overlap:,}")
                    m2.metric("Phenotype IDs unmatched", f"{unmatched_pheno:,}")
                    m3.metric("Genotype IDs unmatched", f"{unmatched_geno:,}")
                    if overlap == len(gids) and len(gids) > 0:
                        st.success("All genotype sample IDs match phenotype IDs exactly.")
                    else:
                        st.warning("Some sample IDs do not match exactly. Review the mapping before analysis; ADEPT does not invent or rewrite identifiers.")
            except Exception as exc:
                st.warning(f"Genotype header check was not completed: {exc}")
        else:
            st.info("Upload a reference genotype panel in the second tab to complete sample matching.")
        st.caption("For very large genotype files, direct server-side paths may be preferable to browser upload.")

elif page == "Image Phenotyping":
    image_intro, image_ref = st.columns([1.25, 1])
    with image_intro:
        st.markdown("<div class='adept-section-label'>IMAGE-TO-PHENOTYPE PIPELINE</div>", unsafe_allow_html=True)
        st.subheader("Nacre segmentation and %PP extraction")
        st.markdown("Upload a shell-image archive and a compatible trained checkpoint. Inspect the generated masks and confirm exact sample-ID matching before merging derived phenotypes.")
        st.caption("The software package does not include the study dataset or trained checkpoint weights.")
    with image_ref:
        shell = asset_path("user_mussel_pearl_composite.png")
        if shell.exists():
            st.image(str(shell), caption="User-provided mussel and pearl photograph · original aspect ratio", width="stretch")
    upload_tab, results_tab = st.tabs(["01 · Upload & configure", "02 · Results & merge"])
    with upload_tab:
        st.markdown("<div class='adept-section-label'>INFERENCE INPUTS</div>", unsafe_allow_html=True)
        st.markdown("<div class='adept-help'><b>Before you start:</b> prepare a ZIP archive of shell images and upload a checkpoint that matches the selected model architecture. The included mussel photographs are decorative references only and are not sent to the inference engine.</div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("<div class='adept-upload-heading'><span class='adept-upload-icon'>▧</span>Image archive and model checkpoint</div><div class='adept-card-copy'>Provide the shell images and the matching trained Full-model weights before running inference.</div>", unsafe_allow_html=True)
            upload_image_col, upload_model_col = st.columns(2)
            with upload_image_col:
                image_zip = st.file_uploader("Shell image archive (ZIP)", type=["zip"], key="shell_image_zip")
            with upload_model_col:
                checkpoint = st.file_uploader("Trained Full-model checkpoint (.pth)", type=["pth", "pt"], key="segmentation_checkpoint")
        if image_zip is not None:
            zip_path = save_upload(image_zip, PATHS["inputs"] / "shell_images.zip")
            try:
                n = safe_extract_zip(zip_path, PATHS["images"])
                SESSION_PATHS["image_dir"] = str(PATHS["images"])
                st.success(f"Extracted {n:,} files into the project image directory.")
            except Exception as exc:
                st.error(f"Could not extract image archive: {exc}")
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
        if st.button("Run segmentation and calculate %PP", type="primary", width="stretch"):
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

    with results_tab:
        pp_path = SESSION_PATHS.get("pp_results")
        if pp_path and Path(pp_path).exists():
            st.subheader("%PP output preview")
            pp_df = pd.read_csv(pp_path)
            st.dataframe(pp_df.head(20), width="stretch")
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
    if not phenotype_path or not Path(phenotype_path).exists() or not genotype_path or not genotype_input_exists(SESSION_PATHS):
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
        if st.button("Save configuration", width="stretch"):
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            SESSION_PATHS["config"] = str(config_path)
            st.success(f"Configuration saved to {config_path.relative_to(ROOT)}")
        left, right = st.columns(2)
        with left:
            if st.button("Generate preflight manifest", type="primary", width="stretch"):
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
            if st.button("Run genomic analysis", width="stretch", disabled=not confirm):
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
            st.dataframe(view[show_cols], width="stretch", hide_index=True)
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
                st.dataframe(raw_pairs.head(10), width="stretch", hide_index=True)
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
                    st.dataframe(summary, width="stretch", hide_index=True)
                    st.subheader("Interchromosomal MULT candidates pending the trait-level admission gate")
                    st.dataframe(formal, width="stretch", hide_index=True)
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
            st.dataframe(ps, width="stretch", hide_index=True)
            st.download_button("Download saved pair summary", Path(pair_summary_path).read_bytes(),
                               file_name="pair_retention_summary.csv", mime="text/csv", key="download_saved_pairs")
            formal_path = SESSION_PATHS.get("pair_formal")
            if formal_path and Path(formal_path).exists():
                st.subheader("Saved interchromosomal MULT candidates pending the trait-level admission gate")
                st.dataframe(pd.read_csv(formal_path), width="stretch", hide_index=True)
        st.info("Interpretation: five-of-five retention is a predictive prioritisation criterion, not a SNP-level significance test or FDR-controlled discovery. Formal routing also requires the trait-level aggregate epistatic component to pass the separate ADEPT admission rule.")

elif page == "Run Center":
    st.markdown("Review outputs generated inside the current project workspace.")
    result_root = PATHS["results"]
    files = sorted([p for p in result_root.rglob("*") if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("No results are available yet. Run image phenotyping or generate a genomic preflight manifest first.")
    else:
        rows = [{"File": str(p.relative_to(PATHS["root"])), "Size (KB)": round(p.stat().st_size / 1024, 1), "Modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")} for p in files[:200]]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        selected = st.selectbox("Preview a result file", [str(p) for p in files if p.suffix.lower() in {".csv", ".json", ".txt", ".log"}] or [""])
        if selected:
            p = Path(selected)
            if p.suffix.lower() == ".csv":
                st.dataframe(pd.read_csv(p).head(200), width="stretch")
            elif p.suffix.lower() == ".json":
                st.json(json.loads(p.read_text(encoding="utf-8")))
            else:
                st.code(p.read_text(encoding="utf-8", errors="replace")[-20000:])
            st.download_button("Download selected file", p.read_bytes(), file_name=p.name)
    st.divider()
    st.subheader("English project report")
    if st.button("Generate English project report", type="primary", width="stretch"):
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
            if st.button(q, width="stretch"):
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
