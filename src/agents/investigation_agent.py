"""Agent 3: Investigation Agent — examines reporting patterns around flagged anomalies."""

from __future__ import annotations

import pandas as pd

from .models import (
    AnomalyOutput,
    InvestigationFinding,
    InvestigationOutput,
    SurveillanceOutput,
)


class InvestigationAgent:
    """Examines reporting patterns, persistence, geographic spread, and backfill artifacts."""

    name = "Investigation Agent"

    def run(
        self,
        surveillance: SurveillanceOutput,
        anomalies: AnomalyOutput,
    ) -> InvestigationOutput:
        """Investigate every flagged week to classify true surges vs. reporting artifacts."""
        if not anomalies.flagged_weeks:
            return InvestigationOutput(
                findings=[],
                overall_assessment=(
                    f"No anomalous weekly surges exceeded the detection threshold (Z >= {anomalies.zscore_threshold:.1f}) "
                    f"for {surveillance.disease} in {surveillance.reporting_year}."
                ),
            )

        weekly = anomalies.enriched_weekly_trends.set_index("mmwr_week")
        filtered_df = surveillance.filtered_df
        flagged_weeks_set = {fw.mmwr_week for fw in anomalies.flagged_weeks}

        findings: list[InvestigationFinding] = []
        confirmed_surges = 0
        localized_clusters = 0
        potential_artifacts = 0

        for fw in anomalies.flagged_weeks:
            week = fw.mmwr_week
            week_slice = filtered_df[filtered_df["mmwr_week"] == week].sort_values("current_week", ascending=False)
            total_week_cases = float(week_slice["current_week"].sum())

            # Contributing areas in this flagged week
            positive_areas = week_slice[week_slice["current_week"] > 0]
            contributing_count = int(len(positive_areas))
            dominant_areas = positive_areas["reporting_area"].head(3).tolist()
            top_area_cases = float(positive_areas["current_week"].iloc[0]) if not positive_areas.empty else 0.0
            top_area_share = (top_area_cases / total_week_cases * 100.0) if total_week_cases > 0 else 0.0

            # Suppression rate during this week
            suppressed_rate = (
                float(week_slice["is_suppressed"].mean())
                if "is_suppressed" in week_slice.columns and not week_slice.empty
                else 0.0
            )

            # Persistence & adjacent-week pattern analysis
            persistence = 1
            for offset in (-2, -1, 1, 2):
                adj = week + offset
                if adj in weekly.index:
                    adj_cases = float(weekly.loc[adj, "cases"])
                    adj_base = float(weekly.loc[adj, "rolling_mean"])
                    if adj in flagged_weeks_set or (adj_base > 0 and adj_cases >= adj_base * 1.25):
                        persistence += 1

            # Check for sharp single-week backfill spike (low before, sharp drop immediately after)
            prev_ratio = 1.0
            next_ratio = 1.0
            if (week - 1) in weekly.index and fw.baseline_mean > 0:
                prev_ratio = float(weekly.loc[week - 1, "cases"]) / fw.baseline_mean
            if (week + 1) in weekly.index and fw.baseline_mean > 0:
                next_ratio = float(weekly.loc[week + 1, "cases"]) / fw.baseline_mean

            is_isolated_rebound = persistence == 1 and prev_ratio < 0.75 and next_ratio < 0.75
            area_spikes_same_week = [r for r in anomalies.flagged_area_records if r.mmwr_week == week]

            # Classify event
            if is_isolated_rebound and len(area_spikes_same_week) <= 1:
                classification = "Potential Reporting Backfill / Artifact"
                confidence = 76
                potential_artifacts += 1
                narrative = (
                    f"Week {week} ({fw.year_week}) shows an isolated {fw.pct_above_baseline:+.1f}% spike "
                    f"bracketed by below-baseline reporting (prev ratio {prev_ratio:.2f}x, next ratio {next_ratio:.2f}x), "
                    f"suggesting delayed batch reporting or data reconciliation."
                )
            elif top_area_share >= 65.0 or (contributing_count <= 2 and len(area_spikes_same_week) <= 2):
                classification = "Localized Outbreak Cluster"
                confidence = min(95, 72 + persistence * 5)
                localized_clusters += 1
                top_label = dominant_areas[0] if dominant_areas else "N/A"
                narrative = (
                    f"Week {week} ({fw.year_week}) surge is heavily concentrated in {top_label} "
                    f"({top_area_share:.1f}% of weekly cases across {contributing_count} active areas), "
                    f"with elevated activity spanning {persistence} neighboring week(s)."
                )
            elif persistence >= 2 or len(area_spikes_same_week) >= 2:
                classification = "Confirmed Multi-Area Surge"
                confidence = min(98, 78 + persistence * 4 + len(area_spikes_same_week) * 2)
                confirmed_surges += 1
                narrative = (
                    f"Week {week} ({fw.year_week}) reflects a sustained, multi-jurisdiction increase across "
                    f"{contributing_count} active areas ({len(area_spikes_same_week)} areas individually flagged), "
                    f"persisting across {persistence} week(s)."
                )
            else:
                classification = "Elevated Activity Requiring Monitoring"
                confidence = 68
                confirmed_surges += 1
                narrative = (
                    f"Week {week} ({fw.year_week}) exceeded baseline by {fw.pct_above_baseline:.1f}% across "
                    f"{contributing_count} reporting areas; monitor subsequent weeks for sustained transmission."
                )

            findings.append(
                InvestigationFinding(
                    mmwr_week=week,
                    year_week=fw.year_week,
                    cases=fw.cases,
                    severity=fw.severity,
                    classification=classification,
                    confidence=confidence,
                    persistence_weeks=persistence,
                    contributing_areas_count=contributing_count,
                    dominant_areas=dominant_areas,
                    top_area_share_pct=round(top_area_share, 1),
                    suppressed_rate_in_week=round(suppressed_rate, 4),
                    narrative=narrative,
                )
            )

        assessment = (
            f"Investigated {len(findings)} flagged week(s): {confirmed_surges} confirmed/sustained surge(s), "
            f"{localized_clusters} localized cluster(s), and {potential_artifacts} potential reporting artifact(s)."
        )

        return InvestigationOutput(
            findings=findings,
            confirmed_surges_count=confirmed_surges,
            localized_clusters_count=localized_clusters,
            potential_artifacts_count=potential_artifacts,
            overall_assessment=assessment,
        )
