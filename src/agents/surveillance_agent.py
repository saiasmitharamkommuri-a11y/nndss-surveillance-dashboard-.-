"""Agent 1: Disease Surveillance Agent — monitors weekly cases and computes weekly trends."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_ROLLING_WINDOW

from .models import SurveillanceOutput


class DiseaseSurveillanceAgent:
    """Monitors filtered NNDSS records and produces weekly case trends."""

    name = "Disease Surveillance Agent"

    def run(
        self,
        df: pd.DataFrame,
        disease: str,
        reporting_year: int,
        reporting_area: str = "All Areas",
    ) -> SurveillanceOutput:
        """Filter dataset for disease/year and monitor weekly case trajectories."""
        disease_df = df[df["disease"] == disease].copy()
        if reporting_area and reporting_area != "All Areas":
            disease_df = disease_df[disease_df["reporting_area"] == reporting_area].copy()

        filtered_df = disease_df[disease_df["mmwr_year"] == int(reporting_year)].copy()
        prior_df = disease_df[disease_df["mmwr_year"] == int(reporting_year) - 1].copy()
        if prior_df.empty:
            prior_df = None

        if filtered_df.empty:
            empty_trends = pd.DataFrame(
                columns=[
                    "mmwr_week",
                    "year_week",
                    "week_date",
                    "cases",
                    "prev_52_max_sum",
                    "active_areas",
                    "reporting_areas",
                    "suppressed_count",
                    "wow_change",
                    "wow_pct_change",
                    "rolling_mean",
                    "rolling_std",
                ]
            )
            empty_areas = pd.DataFrame(columns=["reporting_area", "total_cases", "max_week_cases", "weeks_reported"])
            return SurveillanceOutput(
                disease=disease,
                reporting_year=int(reporting_year),
                reporting_area_filter=reporting_area,
                total_records=0,
                weeks_observed=0,
                areas_observed=0,
                total_cases=0.0,
                weekly_trends=empty_trends,
                filtered_df=filtered_df,
                prior_year_df=prior_df,
                area_summary=empty_areas,
            )

        # Aggregate weekly cases across selected reporting areas
        weekly = (
            filtered_df.groupby("mmwr_week", as_index=False)
            .agg(
                year_week=("year_week", "first"),
                week_date=("week_date", "first") if "week_date" in filtered_df.columns else ("mmwr_week", "first"),
                cases=("current_week", "sum"),
                prev_52_max_sum=("prev_52_weeks_max", "sum"),
                active_areas=("current_week", lambda s: int((s > 0).sum())),
                reporting_areas=("reporting_area", "nunique"),
                suppressed_count=("is_suppressed", "sum") if "is_suppressed" in filtered_df.columns else ("current_week", lambda s: 0),
            )
            .sort_values("mmwr_week")
            .reset_index(drop=True)
        )

        # Week-over-week dynamics
        weekly["wow_change"] = weekly["cases"].diff().fillna(0.0)
        prev_cases = weekly["cases"].shift(1)
        weekly["wow_pct_change"] = np.where(
            prev_cases > 0,
            (weekly["wow_change"] / prev_cases) * 100.0,
            np.nan,
        )

        # Trailing rolling baseline (shifted by 1 week to prevent self-masking spikes)
        shifted = weekly["cases"].shift(1)
        weekly["rolling_mean"] = (
            shifted.rolling(window=DEFAULT_ROLLING_WINDOW, min_periods=1)
            .mean()
            .fillna(weekly["cases"].expanding().mean())
        )
        weekly["rolling_std"] = (
            shifted.rolling(window=DEFAULT_ROLLING_WINDOW, min_periods=2)
            .std(ddof=0)
            .fillna(0.0)
        )

        # Area summary table
        area_summary = (
            filtered_df.groupby("reporting_area", as_index=False)
            .agg(
                total_cases=("current_week", "sum"),
                max_week_cases=("current_week", "max"),
                weeks_reported=("mmwr_week", "nunique"),
            )
            .sort_values("total_cases", ascending=False)
            .reset_index(drop=True)
        )

        latest_row = weekly.iloc[-1]
        return SurveillanceOutput(
            disease=disease,
            reporting_year=int(reporting_year),
            reporting_area_filter=reporting_area,
            total_records=len(filtered_df),
            weeks_observed=int(weekly["mmwr_week"].nunique()),
            areas_observed=int(filtered_df["reporting_area"].nunique()),
            total_cases=float(weekly["cases"].sum()),
            latest_week=int(latest_row["mmwr_week"]),
            latest_week_cases=float(latest_row["cases"]),
            weekly_trends=weekly,
            filtered_df=filtered_df,
            prior_year_df=prior_df,
            area_summary=area_summary,
        )
