#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""See the ADEPT English documentation for method and usage details."""

MUSSEL = {
    "phe1": "SL",
    "phe2": "TSH",
    "phe3": "AARRL",
    "phe4": "SH",
    "phe5": "ShW",
    "phe6": "BW",
    "phe7": "sW",
    "phe8": "SWR",
    "phe14": "dE",
    "phe15": "%PP",
}


DERIVED = {"SWR", "dE"}

PIG = {}   


def pretty(trait, species=None):
    """See the ADEPT English documentation for method and usage details."""
    t = str(trait).strip()
    if species is None or str(species).lower().startswith("mus"):
        if t in MUSSEL:
            return MUSSEL[t]
    if species is None or str(species).lower().startswith("pig"):
        if t in PIG:
            return PIG[t]
    return t


def label(trait, species=None, with_species=True):
    """See the ADEPT English documentation for method and usage details."""
    p = pretty(trait, species)
    if not with_species or species is None:
        return p
    tag = "mus" if str(species).lower().startswith("mus") else str(species)[:3]
    return f"{tag}:{p}"


def is_derived(trait, species=None):
    return pretty(trait, species) in DERIVED



MUSSEL_ORDER = ["SL", "TSH", "AARRL", "SH", "ShW", "BW", "sW", "SWR", "dE", "%PP"]


def sort_key(trait, species=None):
    p = pretty(trait, species)
    if p in MUSSEL_ORDER:
        return (0, MUSSEL_ORDER.index(p))
    return (1, p)
