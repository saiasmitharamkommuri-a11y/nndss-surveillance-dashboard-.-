"""Pydantic data contracts passed between the Dashboard and the 5 Surveillance Agents."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class SequenceEvent(BaseModel):
    """Represents a single step in the multi-agent sequence diagram."""

    step: int
    sender: str
    receiver: str
    message: str
    detail: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


class SurveillanceOutput(BaseModel):
    """Output of Agent 1: Disease Surveillance Agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    disease: str
    reporting_year: int
    reporting_area_filter: str = "All Areas"
    total_records: int
    weeks_observed: int
    areas_observed: int
    total_cases: float
    latest_week: int | None = None
    latest_week_cases: float = 0.0
    weekly_trends: pd.DataFrame
    filtered_df: pd.DataFrame
    prior_year_df: pd.DataFrame | None = None
    area_summary: pd.DataFrame


class FlaggedWeek(BaseModel):
    """A weekly aggregate flagged as anomalous by the Anomaly Detection Agent."""

    mmwr_week: int
    year_week: str
    cases: float
    baseline_mean: float
    z_score: float
    modified_z_score: float
    pct_above_baseline: float
    exceeds_52w_max: bool = False
    severity: str  # Critical | High | Moderate
    reason: str


class FlaggedAreaRecord(BaseModel):
    """An individual reporting-area weekly spike flagged for investigation."""

    reporting_area: str
    mmwr_week: int
    year_week: str
    cases: float
    area_baseline_mean: float
    prev_52_weeks_max: float
    z_score: float
    severity: str
    reason: str


class AnomalyOutput(BaseModel):
    """Output of Agent 2: Anomaly Detection Agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    zscore_threshold: float
    flagged_weeks: list[FlaggedWeek] = Field(default_factory=list)
    flagged_area_records: list[FlaggedAreaRecord] = Field(default_factory=list)
    enriched_weekly_trends: pd.DataFrame
    anomaly_rate: float = 0.0
    highest_severity: str = "Normal"


class InvestigationFinding(BaseModel):
    """Examination of reporting patterns around a flagged anomaly."""

    mmwr_week: int
    year_week: str
    cases: float
    severity: str
    classification: str
    confidence: int  # 0-100
    persistence_weeks: int
    contributing_areas_count: int
    dominant_areas: list[str] = Field(default_factory=list)
    top_area_share_pct: float = 0.0
    suppressed_rate_in_week: float = 0.0
    narrative: str


class InvestigationOutput(BaseModel):
    """Output of Agent 3: Investigation Agent."""

    findings: list[InvestigationFinding] = Field(default_factory=list)
    confirmed_surges_count: int = 0
    localized_clusters_count: int = 0
    potential_artifacts_count: int = 0
    overall_assessment: str = ""


class StatisticalOutput(BaseModel):
    """Output of Agent 4: Statistical Analysis Agent."""

    total_cases: float
    mean_weekly_cases: float
    median_weekly_cases: float
    std_weekly_cases: float
    iqr_weekly_cases: float
    min_weekly_cases: float
    max_weekly_cases: float
    peak_week: int | None = None
    trough_week: int | None = None
    coefficient_of_variation: float = 0.0
    trend_slope: float = 0.0
    trend_r_squared: float = 0.0
    trend_p_value: float = 1.0
    trend_direction: str = "Stable"
    spearman_rho: float = 0.0
    spearman_p_value: float = 1.0
    top_areas: list[dict[str, Any]] = Field(default_factory=list)
    top_1_area_share_pct: float = 0.0
    top_5_areas_share_pct: float = 0.0
    prior_year: int | None = None
    prior_year_cases: float | None = None
    yoy_pct_change: float | None = None


class ReportOutput(BaseModel):
    """Output of Agent 5: Report Generation Agent."""

    title: str
    generated_at: str
    markdown_report: str
    recommendations: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    markdown_path: str | None = None
    json_path: str | None = None


class SurveillancePipelineResult(BaseModel):
    """Full end-to-end execution result returned to the Streamlit Dashboard."""

    surveillance: SurveillanceOutput
    anomalies: AnomalyOutput
    investigation: InvestigationOutput
    statistics: StatisticalOutput
    report: ReportOutput
    sequence_log: list[SequenceEvent] = Field(default_factory=list)
