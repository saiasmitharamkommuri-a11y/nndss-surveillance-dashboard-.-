"""Data Cleaning component for standardizing NNDSS Weekly datasets."""

from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

# Canonical column aliases commonly found across CDC NNDSS exports
COLUMN_ALIASES: dict[str, list[str]] = {
    "reporting_area": [
        "reporting area",
        "reporting_area",
        "state",
        "jurisdiction",
        "area",
        "region",
    ],
    "mmwr_year": [
        "mmwr year",
        "current mmwr year",
        "mmwr_year",
        "current_mmwr_year",
        "reporting year",
        "year",
    ],
    "mmwr_week": [
        "mmwr week",
        "mmwr_week",
        "epi week",
        "reporting week",
        "week",
    ],
    "disease": [
        "label",
        "disease",
        "condition",
        "disease name",
        "notifiable disease",
    ],
    "current_week": [
        "current week",
        "current_week",
        "cases",
        "weekly cases",
        "current week cases",
    ],
    "current_week_flag": [
        "current week, flag",
        "current_week_flag",
        "flag",
        "current week flag",
    ],
    "prev_52_weeks_max": [
        "previous 52 weeks max",
        "prev_52_weeks_max",
        "previous 52 weeks maximum",
        "52 week max",
    ],
    "prev_52_weeks_max_flag": [
        "previous 52 weeks max, flag",
        "prev_52_weeks_max_flag",
    ],
    "cum_ytd": ["cum ytd", "cum_ytd", "cumulative ytd", "cumulative cases"],
    "location_1": ["location 1", "location_1"],
    "location_2": ["location 2", "location_2"],
}

SUPPRESSION_FLAGS = {"N", "U", "NP", "NA", "NC"}

AGGREGATE_REPORTING_AREAS = {
    "TOTAL",
    "US RESIDENTS",
    "U.S. RESIDENTS",
    "NON-US RESIDENTS",
    "NON-U.S. RESIDENTS",
    "TERRITORIES",
    "US TERRITORIES",
    "U.S. TERRITORIES",
    "NEW ENGLAND",
    "MID. ATLANTIC",
    "MID ATLANTIC",
    "E.N. CENTRAL",
    "W.N. CENTRAL",
    "S. ATLANTIC",
    "E.S. CENTRAL",
    "W.S. CENTRAL",
    "MOUNTAIN",
    "PACIFIC",
}


def _normalize_header(name: str) -> str:
    """Normalize header whitespace, underscores, and casing for flexible alias matching."""
    return re.sub(r"\s+", " ", name.strip().lower().replace("_", " "))


def _map_columns(columns: pd.Index) -> dict[str, str]:
    """Map raw CSV headers to canonical NNDSS schema column names."""
    normalized_lookup: dict[str, str] = {}
    for col in columns:
        norm = _normalize_header(str(col))
        if norm not in normalized_lookup:
            normalized_lookup[norm] = col

    rename_map: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            norm_alias = _normalize_header(alias)
            if norm_alias in normalized_lookup and normalized_lookup[norm_alias] not in rename_map:
                rename_map[normalized_lookup[norm_alias]] = canonical
                break

    # Substring fallback for MMWR year/week variations (e.g., "Current MMWR Year", "MMWR Reporting Week")
    if "mmwr_year" not in rename_map.values():
        for raw_col in columns:
            norm = _normalize_header(str(raw_col))
            if "mmwr" in norm and "year" in norm and raw_col not in rename_map:
                rename_map[raw_col] = "mmwr_year"
                break

    if "mmwr_week" not in rename_map.values():
        for raw_col in columns:
            norm = _normalize_header(str(raw_col))
            if "mmwr" in norm and "week" in norm and raw_col not in rename_map:
                rename_map[raw_col] = "mmwr_week"
                break

    return rename_map


def _parse_nndss_numeric(series: pd.Series, dash_as_zero: bool = True) -> pd.Series:
    """Convert raw NNDSS numeric strings (with commas or flags) into floats."""
    cleaned = series.astype(str).str.strip()
    if dash_as_zero:
        cleaned = cleaned.replace({"-": "0", "—": "0"})
    cleaned = cleaned.replace(
        {"": np.nan, "nan": np.nan, "None": np.nan, "N": np.nan, "U": np.nan, "NP": np.nan, "NA": np.nan}
    )
    cleaned = cleaned.str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _mmwr_week_start(year: int, week: int) -> pd.Timestamp:
    """Compute approximate start date (Sunday/Monday) for an MMWR year and week."""
    try:
        # MMWR week 1 is the first week with at least 4 days in the new year
        jan4 = date(int(year), 1, 4)
        week1_start = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
        target = week1_start + timedelta(weeks=int(week) - 1)
        return pd.Timestamp(target)
    except Exception:
        return pd.NaT


def _clean_text_fast(series: pd.Series) -> pd.Series:
    """Normalize whitespace on string columns using unique-value mapping (fast on 400k+ rows)."""
    filled = series.fillna("").astype(str)
    unique_vals = filled.unique()
    mapping = {val: " ".join(val.split()) for val in unique_vals}
    return filled.map(mapping)


def clean_nndss_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize a raw NNDSS weekly surveillance DataFrame.

    Args:
        raw_df: Raw DataFrame loaded from CSV.

    Returns:
        Cleaned DataFrame with canonical column names, typed values, and derived dates.
    """
    df = raw_df.copy()

    # Coalesce multiple "Cum YYYY" columns (e.g. Cum 2024, Cum 2025, Cum 2026) before renaming
    cum_year_cols = [c for c in df.columns if re.match(r"^cum\s+\d{4}$", str(c).strip(), re.IGNORECASE)]
    rename_map = _map_columns(df.columns)
    df = df.rename(columns=rename_map)

    if "cum_ytd" not in df.columns and cum_year_cols:
        parsed_cums = pd.concat(
            [_parse_nndss_numeric(df[c], dash_as_zero=True) for c in cum_year_cols],
            axis=1,
        )
        df["cum_ytd"] = parsed_cums.max(axis=1, skipna=True).fillna(0.0)
        df = df.drop(columns=[c for c in cum_year_cols if c in df.columns])

    # Clean text columns efficiently
    for text_col in ("reporting_area", "disease", "current_week_flag", "prev_52_weeks_max_flag"):
        if text_col in df.columns:
            df[text_col] = _clean_text_fast(df[text_col])

    if "current_week_flag" not in df.columns:
        df["current_week_flag"] = ""

    if "reporting_area" in df.columns:
        df["is_aggregate_area"] = df["reporting_area"].str.upper().isin(AGGREGATE_REPORTING_AREAS)
    else:
        df["is_aggregate_area"] = False

    # Preserve suppression/availability info before numeric coercion
    if "current_week" in df.columns:
        raw_cw = df["current_week"].fillna("").astype(str).str.strip().str.upper()
        flag_upper = df["current_week_flag"].str.upper()
        df["is_suppressed"] = raw_cw.isin(SUPPRESSION_FLAGS) | flag_upper.isin(SUPPRESSION_FLAGS)
        df["current_week"] = _parse_nndss_numeric(df["current_week"], dash_as_zero=True)
        # Fill suppressed values with 0 for continuous trend aggregation while keeping flag
        df["current_week"] = df["current_week"].fillna(0.0)
    else:
        df["is_suppressed"] = False

    if "prev_52_weeks_max" in df.columns:
        df["prev_52_weeks_max"] = _parse_nndss_numeric(df["prev_52_weeks_max"], dash_as_zero=True).fillna(0.0)
    else:
        df["prev_52_weeks_max"] = 0.0

    if "cum_ytd" in df.columns:
        df["cum_ytd"] = _parse_nndss_numeric(df["cum_ytd"], dash_as_zero=True).fillna(0.0)
    else:
        df["cum_ytd"] = 0.0

    # Parse MMWR Year and Week
    for int_col in ("mmwr_year", "mmwr_week"):
        if int_col in df.columns:
            df[int_col] = pd.to_numeric(df[int_col], errors="coerce")

    # Drop duplicate surveillance records on natural key if present
    key_cols = [c for c in ("reporting_area", "mmwr_year", "mmwr_week", "disease") if c in df.columns]
    if len(key_cols) == 4:
        df = df.drop_duplicates(subset=key_cols, keep="last")

    # Derive time index columns via unique (year, week) pairs for O(unique_weeks) speed
    if {"mmwr_year", "mmwr_week"}.issubset(df.columns):
        df = df.drop(columns=[c for c in ("week_date", "year_week") if c in df.columns])
        valid_mask = df["mmwr_year"].notna() & df["mmwr_week"].notna()
        unique_yw = df.loc[valid_mask, ["mmwr_year", "mmwr_week"]].drop_duplicates().copy()
        unique_yw["week_date"] = [
            _mmwr_week_start(int(y), int(w))
            for y, w in zip(unique_yw["mmwr_year"], unique_yw["mmwr_week"])
        ]
        unique_yw["year_week"] = [
            f"{int(y)}-W{int(w):02d}"
            for y, w in zip(unique_yw["mmwr_year"], unique_yw["mmwr_week"])
        ]
        df = df.merge(unique_yw, on=["mmwr_year", "mmwr_week"], how="left")
        df["year_week"] = df["year_week"].fillna("")

    return df.reset_index(drop=True)
