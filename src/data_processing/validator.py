"""Data Validation component for verifying cleaned NNDSS Weekly datasets."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

REQUIRED_COLUMNS = ["reporting_area", "mmwr_year", "mmwr_week", "disease", "current_week"]


class ValidationReport(BaseModel):
    """Structured outcome from validating a cleaned NNDSS dataset."""

    is_valid: bool
    total_rows: int
    valid_rows: int
    dropped_rows: int
    diseases_count: int = 0
    areas_count: int = 0
    years_available: list[int] = Field(default_factory=list)
    missing_or_suppressed_rate: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


def validate_nndss_data(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate cleaned NNDSS surveillance records and filter invalid rows.

    Args:
        df: Cleaned DataFrame produced by ``clean_nndss_data``.

    Returns:
        Tuple of (validated DataFrame, ValidationReport).
    """
    total_rows = len(df)
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        detected = ", ".join(str(c) for c in df.columns[:15])
        errors.append(
            f"Missing required columns after normalization: {', '.join(missing_cols)}. "
            f"Detected columns: {detected}"
        )
        return df.iloc[0:0].copy(), ValidationReport(
            is_valid=False,
            total_rows=total_rows,
            valid_rows=0,
            dropped_rows=total_rows,
            errors=errors,
        )

    work_df = df.copy()

    # Validate non-empty identifiers
    valid_mask = (
        work_df["reporting_area"].astype(str).str.len().gt(0)
        & work_df["disease"].astype(str).str.len().gt(0)
        & work_df["mmwr_year"].between(1990, 2100, inclusive="both")
        & work_df["mmwr_week"].between(1, 53, inclusive="both")
    )

    invalid_id_count = int((~valid_mask).sum())
    if invalid_id_count > 0:
        warnings.append(f"Dropped {invalid_id_count} rows with invalid year/week or missing disease/area.")

    work_df = work_df.loc[valid_mask].copy()
    work_df["mmwr_year"] = work_df["mmwr_year"].astype(int)
    work_df["mmwr_week"] = work_df["mmwr_week"].astype(int)

    # Guard against negative case counts
    neg_mask = work_df["current_week"] < 0
    if neg_mask.any():
        neg_count = int(neg_mask.sum())
        warnings.append(f"Clamped {neg_count} negative current_week values to 0.")
        work_df.loc[neg_mask, "current_week"] = 0.0

    work_df = work_df.sort_values(["disease", "mmwr_year", "mmwr_week", "reporting_area"]).reset_index(drop=True)

    valid_rows = len(work_df)
    if valid_rows == 0:
        errors.append("No valid surveillance records remain after validation.")

    suppressed_rate = (
        float(work_df["is_suppressed"].mean()) if "is_suppressed" in work_df.columns and valid_rows > 0 else 0.0
    )
    if suppressed_rate > 0.4:
        warnings.append(
            f"High suppression/unavailable flag rate detected ({suppressed_rate:.1%}). Interpret low counts carefully."
        )

    years = sorted(int(y) for y in work_df["mmwr_year"].unique()) if valid_rows > 0 else []
    diseases_count = int(work_df["disease"].nunique()) if valid_rows > 0 else 0
    areas_count = int(work_df["reporting_area"].nunique()) if valid_rows > 0 else 0

    report = ValidationReport(
        is_valid=len(errors) == 0 and valid_rows > 0,
        total_rows=total_rows,
        valid_rows=valid_rows,
        dropped_rows=total_rows - valid_rows,
        diseases_count=diseases_count,
        areas_count=areas_count,
        years_available=years,
        missing_or_suppressed_rate=round(suppressed_rate, 4),
        warnings=warnings,
        errors=errors,
        summary_metrics={
            "total_reported_cases": float(work_df["current_week"].sum()) if valid_rows > 0 else 0.0,
            "week_range": (
                f"{int(work_df['mmwr_week'].min())}–{int(work_df['mmwr_week'].max())}" if valid_rows > 0 else "N/A"
            ),
        },
    )
    return work_df, report
