"""Agent 5: Report Generation Agent — synthesizes findings into structured surveillance reports."""

from __future__ import annotations

from datetime import datetime

from src.storage import StorageManager

from .models import (
    AnomalyOutput,
    InvestigationOutput,
    ReportOutput,
    StatisticalOutput,
    SurveillanceOutput,
)


class ReportGenerationAgent:
    """Generates executive Markdown & JSON surveillance reports and stores them in Layer 4."""

    name = "Report Generation Agent"

    def __init__(self, storage_manager: StorageManager | None = None) -> None:
        self.storage = storage_manager or StorageManager()

    def run(
        self,
        surveillance: SurveillanceOutput,
        anomalies: AnomalyOutput,
        investigation: InvestigationOutput,
        statistics: StatisticalOutput,
        save_to_storage: bool = True,
    ) -> ReportOutput:
        """Compile all upstream agent results into a final public health surveillance report."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        title = (
            f"NNDSS Disease Surveillance Report: {surveillance.disease} "
            f"({surveillance.reporting_year})"
        )

        recommendations = self._build_recommendations(surveillance, anomalies, investigation, statistics)

        lines: list[str] = [
            f"# {title}",
            "",
            f"- **Generated At:** {now_str}",
            f"- **Scope:** {surveillance.disease} | MMWR Year {surveillance.reporting_year} | Filter: {surveillance.reporting_area_filter}",
            f"- **Alert Status:** **{anomalies.highest_severity}** ({len(anomalies.flagged_weeks)} anomalous week(s) across {surveillance.weeks_observed} observed weeks)",
            "",
            "## 1. Executive Summary",
            (
                f"During MMWR Year **{surveillance.reporting_year}**, **{statistics.total_cases:,.0f}** total cases of "
                f"**{surveillance.disease}** were recorded across **{surveillance.areas_observed}** reporting area(s) "
                f"over **{surveillance.weeks_observed}** weeks (mean **{statistics.mean_weekly_cases:,.1f}** cases/week, "
                f"median **{statistics.median_weekly_cases:,.1f}**). "
                f"Overall weekly trajectory is classified as **{statistics.trend_direction}** "
                f"(linear slope: `{statistics.trend_slope:+.2f}` cases/week, Spearman rho: `{statistics.spearman_rho:+.2f}`)."
            ),
            "",
            f"> **Investigation Summary:** {investigation.overall_assessment}",
            "",
            "## 2. Statistical Summary",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Total Reported Cases | {statistics.total_cases:,.0f} |",
            f"| Mean / Median Weekly Cases | {statistics.mean_weekly_cases:,.2f} / {statistics.median_weekly_cases:,.2f} |",
            f"| Weekly Std Dev / IQR | {statistics.std_weekly_cases:,.2f} / {statistics.iqr_weekly_cases:,.2f} |",
            f"| Peak Week (Cases) | MMWR Week {statistics.peak_week} ({statistics.max_weekly_cases:,.0f} cases) |",
            f"| Trough Week (Cases) | MMWR Week {statistics.trough_week} ({statistics.min_weekly_cases:,.0f} cases) |",
            f"| Trend Direction (p-value) | {statistics.trend_direction} (p = {statistics.trend_p_value:.4f}) |",
            f"| Top-1 / Top-5 Area Share | {statistics.top_1_area_share_pct:.1f}% / {statistics.top_5_areas_share_pct:.1f}% |",
        ]

        if statistics.yoy_pct_change is not None:
            lines.append(
                f"| Year-over-Year vs {statistics.prior_year} | {statistics.yoy_pct_change:+.1f}% "
                f"({statistics.prior_year_cases:,.0f} prior year cases) |"
            )

        lines.extend(["", "## 3. Anomaly Alerts & Investigation Findings"])
        if not anomalies.flagged_weeks:
            lines.append("No anomalous weekly spikes were detected under the configured Z-score threshold.")
        else:
            lines.extend(
                [
                    "| MMWR Week | Cases | Baseline Mean | Z-Score | Severity | Investigation Classification | Confidence |",
                    "| :--- | ---: | ---: | ---: | :--- | :--- | ---: |",
                ]
            )
            finding_by_week = {f.mmwr_week: f for f in investigation.findings}
            for fw in anomalies.flagged_weeks:
                finding = finding_by_week.get(fw.mmwr_week)
                cls_name = finding.classification if finding else "Unclassified"
                conf = f"{finding.confidence}%" if finding else "N/A"
                lines.append(
                    f"| {fw.year_week} | {fw.cases:,.0f} | {fw.baseline_mean:,.1f} | "
                    f"{fw.z_score:.2f} | {fw.severity} | {cls_name} | {conf} |"
                )

            lines.append("")
            lines.append("### Detailed Investigation Notes")
            for f in investigation.findings:
                areas_str = ", ".join(f.dominant_areas) if f.dominant_areas else "None"
                lines.append(f"- **{f.year_week} ({f.severity} — {f.classification})**: {f.narrative} Dominant areas: *{areas_str}*.")

        lines.extend(["", "## 4. Top Reporting Areas"])
        if statistics.top_areas:
            lines.extend(
                [
                    "| Reporting Area | Total Cases | Share of Total | Peak Week Cases |",
                    "| :--- | ---: | ---: | ---: |",
                ]
            )
            for item in statistics.top_areas:
                lines.append(
                    f"| {item['reporting_area']} | {item['total_cases']:,.0f} | "
                    f"{item['share_pct']:.1f}% | {item['max_week_cases']:,.0f} |"
                )
        else:
            lines.append("No reporting area breakdown available.")

        lines.extend(["", "## 5. Public Health Recommendations"])
        for idx, rec in enumerate(recommendations, start=1):
            lines.append(f"{idx}. {rec}")

        markdown_report = "\n".join(lines)

        payload = {
            "title": title,
            "generated_at": now_str,
            "scope": {
                "disease": surveillance.disease,
                "reporting_year": surveillance.reporting_year,
                "reporting_area": surveillance.reporting_area_filter,
                "weeks_observed": surveillance.weeks_observed,
                "areas_observed": surveillance.areas_observed,
            },
            "highest_severity": anomalies.highest_severity,
            "statistics": statistics.model_dump(),
            "flagged_weeks": [fw.model_dump() for fw in anomalies.flagged_weeks],
            "investigation": investigation.model_dump(),
            "recommendations": recommendations,
        }

        md_path: str | None = None
        json_path: str | None = None
        if save_to_storage:
            saved = self.storage.save_report(
                report_markdown=markdown_report,
                report_payload=payload,
                disease=surveillance.disease,
                reporting_year=surveillance.reporting_year,
            )
            md_path = str(saved["markdown"])
            json_path = str(saved["json"])

        return ReportOutput(
            title=title,
            generated_at=now_str,
            markdown_report=markdown_report,
            recommendations=recommendations,
            payload=payload,
            markdown_path=md_path,
            json_path=json_path,
        )

    def _build_recommendations(
        self,
        surveillance: SurveillanceOutput,
        anomalies: AnomalyOutput,
        investigation: InvestigationOutput,
        statistics: StatisticalOutput,
    ) -> list[str]:
        """Generate tailored public health actions based on agent findings."""
        recs: list[str] = []

        if investigation.confirmed_surges_count > 0:
            recs.append(
                f"Initiate heightened epidemiological alert for {surveillance.disease}: "
                f"{investigation.confirmed_surges_count} confirmed/sustained multi-area surge(s) require cross-jurisdiction coordination."
            )
        if investigation.localized_clusters_count > 0:
            top_area = statistics.top_areas[0]["reporting_area"] if statistics.top_areas else "affected jurisdictions"
            recs.append(
                f"Deploy targeted local investigation in {top_area} and adjacent areas to verify cluster transmission chains and laboratory confirmations."
            )
        if investigation.potential_artifacts_count > 0:
            recs.append(
                f"Audit {investigation.potential_artifacts_count} isolated spike week(s) with state health departments for batch backfill or reporting lag reconciliation."
            )
        if statistics.trend_direction == "Increasing":
            recs.append(
                f"Upward seasonal/annual trend detected (slope {statistics.trend_slope:+.2f} cases/week); review healthcare capacity and proactive prevention messaging."
            )
        if not recs:
            recs.append(
                f"Maintain routine weekly NNDSS monitoring for {surveillance.disease}; no immediate escalation thresholds breached."
            )
        return recs
