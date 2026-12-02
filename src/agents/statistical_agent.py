"""Agent 4: Statistical Analysis Agent — calculates descriptive, trend, and concentration statistics."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .models import InvestigationOutput, StatisticalOutput, SurveillanceOutput


class StatisticalAnalysisAgent:
    """Performs statistical and epidemiological trend analysis."""

    name = "Statistical Analysis Agent"

    def run(
        self,
        surveillance: SurveillanceOutput,
        investigation: InvestigationOutput,
    ) -> StatisticalOutput:
        """Compute summary statistics, linear/monotonic trends, geographic concentration, and YoY change."""
        weekly = surveillance.weekly_trends
        if weekly.empty:
            return StatisticalOutput(
                total_cases=0.0,
                mean_weekly_cases=0.0,
                median_weekly_cases=0.0,
                std_weekly_cases=0.0,
                iqr_weekly_cases=0.0,
                min_weekly_cases=0.0,
                max_weekly_cases=0.0,
            )

        cases = weekly["cases"].to_numpy(dtype=float)
        weeks = weekly["mmwr_week"].to_numpy(dtype=float)

        total_cases = float(np.sum(cases))
        mean_val = float(np.mean(cases))
        median_val = float(np.median(cases))
        std_val = float(np.std(cases, ddof=1)) if len(cases) > 1 else 0.0
        q75, q25 = np.percentile(cases, [75, 25]) if len(cases) > 0 else (0.0, 0.0)
        iqr_val = float(q75 - q25)
        min_val = float(np.min(cases))
        max_val = float(np.max(cases))
        cv = (std_val / mean_val) if mean_val > 0 else 0.0

        peak_idx = int(np.argmax(cases))
        trough_idx = int(np.argmin(cases))
        peak_week = int(weeks[peak_idx])
        trough_week = int(weeks[trough_idx])

        # Linear regression & Spearman rank correlation
        slope = 0.0
        r_squared = 0.0
        p_value = 1.0
        spearman_rho = 0.0
        spearman_p = 1.0
        trend_direction = "Stable"

        if len(cases) >= 3 and np.std(cases) > 0:
            reg = stats.linregress(weeks, cases)
            slope = float(reg.slope)
            r_squared = float(reg.rvalue ** 2)
            p_value = float(reg.pvalue)

            rho, sp_p = stats.spearmanr(weeks, cases)
            spearman_rho = float(rho) if not np.isnan(rho) else 0.0
            spearman_p = float(sp_p) if not np.isnan(sp_p) else 1.0

            if p_value < 0.10 or abs(spearman_rho) >= 0.35:
                if slope > 0:
                    trend_direction = "Increasing"
                elif slope < 0:
                    trend_direction = "Decreasing"

        # Geographic concentration from area summary
        area_df = surveillance.area_summary
        top_areas: list[dict] = []
        top_1_share = 0.0
        top_5_share = 0.0
        if not area_df.empty and total_cases > 0:
            top5 = area_df.head(5)
            top_1_share = float(top5.iloc[0]["total_cases"]) / total_cases * 100.0
            top_5_share = float(top5["total_cases"].sum()) / total_cases * 100.0
            for _, row in top5.iterrows():
                area_total = float(row["total_cases"])
                top_areas.append(
                    {
                        "reporting_area": str(row["reporting_area"]),
                        "total_cases": round(area_total, 1),
                        "share_pct": round(area_total / total_cases * 100.0, 1),
                        "max_week_cases": round(float(row["max_week_cases"]), 1),
                    }
                )

        # Year-over-Year comparison if prior year data exists
        prior_year = None
        prior_year_cases = None
        yoy_pct_change = None
        if surveillance.prior_year_df is not None and not surveillance.prior_year_df.empty:
            prior_year = surveillance.reporting_year - 1
            prior_year_cases = float(surveillance.prior_year_df["current_week"].sum())
            if prior_year_cases > 0:
                yoy_pct_change = round((total_cases - prior_year_cases) / prior_year_cases * 100.0, 1)

        return StatisticalOutput(
            total_cases=round(total_cases, 1),
            mean_weekly_cases=round(mean_val, 2),
            median_weekly_cases=round(median_val, 2),
            std_weekly_cases=round(std_val, 2),
            iqr_weekly_cases=round(iqr_val, 2),
            min_weekly_cases=round(min_val, 1),
            max_weekly_cases=round(max_val, 1),
            peak_week=peak_week,
            trough_week=trough_week,
            coefficient_of_variation=round(cv, 3),
            trend_slope=round(slope, 3),
            trend_r_squared=round(r_squared, 3),
            trend_p_value=round(p_value, 4),
            trend_direction=trend_direction,
            spearman_rho=round(spearman_rho, 3),
            spearman_p_value=round(spearman_p, 4),
            top_areas=top_areas,
            top_1_area_share_pct=round(top_1_share, 1),
            top_5_areas_share_pct=round(top_5_share, 1),
            prior_year=prior_year,
            prior_year_cases=round(prior_year_cases, 1) if prior_year_cases is not None else None,
            yoy_pct_change=yoy_pct_change,
        )
