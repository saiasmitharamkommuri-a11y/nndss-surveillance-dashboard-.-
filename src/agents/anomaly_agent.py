"""Agent 2: Anomaly Detection Agent — detects unusual increases in weekly trends and area records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_MIN_BASELINE_WEEKS, DEFAULT_ZSCORE_THRESHOLD

from .models import AnomalyOutput, FlaggedAreaRecord, FlaggedWeek, SurveillanceOutput


def _classify_severity(z_score: float, pct_above: float, exceeds_52w: bool) -> str:
    """Assign an epidemiological alert severity level."""
    if z_score >= 3.5 or pct_above >= 150.0 or (exceeds_52w and z_score >= 2.5):
        return "Critical"
    if z_score >= 2.5 or pct_above >= 80.0 or exceeds_52w:
        return "High"
    return "Moderate"


class AnomalyDetectionAgent:
    """Detects unusual weekly surges and area-level spikes from SurveillanceOutput."""

    name = "Anomaly Detection Agent"

    def run(
        self,
        surveillance: SurveillanceOutput,
        zscore_threshold: float = DEFAULT_ZSCORE_THRESHOLD,
    ) -> AnomalyOutput:
        """Analyze weekly trends and individual reporting areas for statistical anomalies."""
        weekly = surveillance.weekly_trends.copy()
        if weekly.empty:
            weekly["z_score"] = pd.Series(dtype=float)
            weekly["modified_z_score"] = pd.Series(dtype=float)
            weekly["is_anomaly"] = pd.Series(dtype=bool)
            weekly["severity"] = pd.Series(dtype=str)
            return AnomalyOutput(
                zscore_threshold=zscore_threshold,
                enriched_weekly_trends=weekly,
            )

        # Global median & MAD for robust Modified Z-score
        median_cases = float(weekly["cases"].median())
        mad = float(np.median(np.abs(weekly["cases"] - median_cases)))
        global_std = float(weekly["cases"].std(ddof=0))

        z_scores: list[float] = []
        mod_z_scores: list[float] = []
        is_anomaly_flags: list[bool] = []
        severities: list[str] = []
        flagged_weeks: list[FlaggedWeek] = []

        for idx, row in weekly.iterrows():
            cases = float(row["cases"])
            baseline_mean = float(row["rolling_mean"])
            baseline_std = float(row["rolling_std"])

            # Use rolling std when meaningful, otherwise fall back to global std or sqrt(baseline)
            effective_std = baseline_std if baseline_std > 1e-6 else max(global_std * 0.5, np.sqrt(max(baseline_mean, 1.0)))
            z_score = (cases - baseline_mean) / effective_std if effective_std > 0 else 0.0

            if mad > 1e-6:
                mod_z = 0.6745 * (cases - median_cases) / mad
            else:
                mod_z = (cases - median_cases) / max(global_std, 1.0) if global_std > 0 else 0.0

            pct_above = ((cases - baseline_mean) / baseline_mean * 100.0) if baseline_mean > 0 else (100.0 if cases > 0 else 0.0)
            prev_52_sum = float(row.get("prev_52_max_sum", 0.0))
            exceeds_52w = bool(prev_52_sum > 0 and cases > prev_52_sum)

            # Avoid flagging trivial noise in earliest baseline ramp-up unless extreme
            enough_history = idx >= min(DEFAULT_MIN_BASELINE_WEEKS - 1, max(1, len(weekly) // 4))
            triggered = False
            reasons: list[str] = []

            if enough_history and z_score >= zscore_threshold and cases > 0:
                triggered = True
                reasons.append(f"Rolling Z-score {z_score:.2f} >= {zscore_threshold:.1f}")
            if enough_history and mod_z >= (zscore_threshold + 0.5) and pct_above >= 40.0 and cases > 0:
                triggered = True
                reasons.append(f"Modified Z-score {mod_z:.2f} (+{pct_above:.0f}% vs baseline)")
            if exceeds_52w and cases > 0:
                triggered = True
                reasons.append("Exceeded aggregated 52-week historical maximum")

            sev = _classify_severity(z_score, pct_above, exceeds_52w) if triggered else "Normal"

            z_scores.append(round(float(z_score), 3))
            mod_z_scores.append(round(float(mod_z), 3))
            is_anomaly_flags.append(triggered)
            severities.append(sev)

            if triggered:
                flagged_weeks.append(
                    FlaggedWeek(
                        mmwr_week=int(row["mmwr_week"]),
                        year_week=str(row["year_week"]),
                        cases=round(cases, 1),
                        baseline_mean=round(baseline_mean, 2),
                        z_score=round(float(z_score), 2),
                        modified_z_score=round(float(mod_z), 2),
                        pct_above_baseline=round(float(pct_above), 1),
                        exceeds_52w_max=exceeds_52w,
                        severity=sev,
                        reason="; ".join(reasons),
                    )
                )

        weekly["z_score"] = z_scores
        weekly["modified_z_score"] = mod_z_scores
        weekly["is_anomaly"] = is_anomaly_flags
        weekly["severity"] = severities

        # Area-level spike detection
        flagged_area_records = self._detect_area_spikes(surveillance.filtered_df, zscore_threshold)

        anomaly_rate = len(flagged_weeks) / len(weekly) if len(weekly) > 0 else 0.0
        severity_rank = {"Critical": 3, "High": 2, "Moderate": 1, "Normal": 0}
        highest_severity = "Normal"
        for fw in flagged_weeks:
            if severity_rank.get(fw.severity, 0) > severity_rank[highest_severity]:
                highest_severity = fw.severity

        return AnomalyOutput(
            zscore_threshold=zscore_threshold,
            flagged_weeks=flagged_weeks,
            flagged_area_records=flagged_area_records,
            enriched_weekly_trends=weekly,
            anomaly_rate=round(anomaly_rate, 4),
            highest_severity=highest_severity,
        )

    def _detect_area_spikes(
        self,
        filtered_df: pd.DataFrame,
        zscore_threshold: float,
    ) -> list[FlaggedAreaRecord]:
        """Flag individual reporting areas exhibiting sharp single-week surges."""
        flagged: list[FlaggedAreaRecord] = []
        if filtered_df.empty:
            return flagged

        for area, group in filtered_df.groupby("reporting_area"):
            grp = group.sort_values("mmwr_week")
            if len(grp) < 4:
                continue

            cases_arr = grp["current_week"].to_numpy(dtype=float)
            mean_val = float(np.mean(cases_arr))
            std_val = float(np.std(cases_arr, ddof=0))
            if mean_val <= 0 and np.max(cases_arr) <= 0:
                continue

            effective_std = std_val if std_val > 1e-6 else max(np.sqrt(max(mean_val, 1.0)), 1.0)
            for _, row in grp.iterrows():
                val = float(row["current_week"])
                prev_max = float(row.get("prev_52_weeks_max", 0.0))
                z = (val - mean_val) / effective_std
                exceeds_52 = prev_max > 0 and val > prev_max

                if (z >= zscore_threshold and val >= max(3.0, mean_val * 1.4)) or (exceeds_52 and val >= max(5.0, mean_val * 1.3)):
                    pct = ((val - mean_val) / mean_val * 100.0) if mean_val > 0 else 100.0
                    sev = _classify_severity(z, pct, exceeds_52)
                    reasons = []
                    if z >= zscore_threshold:
                        reasons.append(f"Area Z-score {z:.2f}")
                    if exceeds_52:
                        reasons.append(f"Exceeded 52-wk max ({prev_max:.0f})")
                    flagged.append(
                        FlaggedAreaRecord(
                            reporting_area=str(area),
                            mmwr_week=int(row["mmwr_week"]),
                            year_week=str(row.get("year_week", "")),
                            cases=round(val, 1),
                            area_baseline_mean=round(mean_val, 2),
                            prev_52_weeks_max=round(prev_max, 1),
                            z_score=round(float(z), 2),
                            severity=sev,
                            reason="; ".join(reasons),
                        )
                    )

        # Keep most significant area records sorted by Z-score descending
        flagged.sort(key=lambda r: (r.z_score, r.cases), reverse=True)
        return flagged[:50]
