"""Orchestrator coordinating the 5-Agent Sequence Diagram execution."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from src.config import DEFAULT_ZSCORE_THRESHOLD
from src.storage import StorageManager

from .anomaly_agent import AnomalyDetectionAgent
from .investigation_agent import InvestigationAgent
from .models import SequenceEvent, SurveillancePipelineResult
from .report_agent import ReportGenerationAgent
from .statistical_agent import StatisticalAnalysisAgent
from .surveillance_agent import DiseaseSurveillanceAgent

StepCallback = Callable[[SequenceEvent], None]


class SurveillanceOrchestrator:
    """Executes the exact multi-agent sequence shown in the architecture & sequence diagrams."""

    def __init__(self, storage_manager: StorageManager | None = None) -> None:
        self.storage = storage_manager or StorageManager()
        self.surveillance_agent = DiseaseSurveillanceAgent()
        self.anomaly_agent = AnomalyDetectionAgent()
        self.investigation_agent = InvestigationAgent()
        self.statistical_agent = StatisticalAnalysisAgent()
        self.report_agent = ReportGenerationAgent(storage_manager=self.storage)

    def run(
        self,
        processed_df: pd.DataFrame,
        disease: str,
        reporting_year: int,
        reporting_area: str = "All Areas",
        zscore_threshold: float = DEFAULT_ZSCORE_THRESHOLD,
        save_report: bool = True,
        on_step: StepCallback | None = None,
    ) -> SurveillancePipelineResult:
        """Run all 5 agents sequentially and record the full interaction trace."""
        sequence_log: list[SequenceEvent] = []
        step_num = 0

        def record(sender: str, receiver: str, message: str, detail: str = "") -> None:
            nonlocal step_num
            step_num += 1
            event = SequenceEvent(
                step=step_num,
                sender=sender,
                receiver=receiver,
                message=message,
                detail=detail,
            )
            sequence_log.append(event)
            if on_step is not None:
                on_step(event)

        # 1. User -> Dashboard
        record(
            "User",
            "Dashboard",
            "Select disease and reporting year",
            f"{disease} | Year {reporting_year} | Area: {reporting_area}",
        )

        # 2. Dashboard -> Surveillance Agent
        record(
            "Dashboard",
            "Surveillance Agent",
            "Send filtered dataset",
            f"Input dataset: {len(processed_df):,} total processed records",
        )

        # 3. Surveillance Agent -> Surveillance Agent (Monitor weekly cases)
        surveillance_out = self.surveillance_agent.run(
            df=processed_df,
            disease=disease,
            reporting_year=reporting_year,
            reporting_area=reporting_area,
        )
        record(
            "Surveillance Agent",
            "Surveillance Agent",
            "Monitor weekly cases",
            f"Aggregated {surveillance_out.weeks_observed} weeks, {surveillance_out.total_cases:,.0f} total cases",
        )

        # 4. Surveillance Agent -> Anomaly Agent
        record(
            "Surveillance Agent",
            "Anomaly Agent",
            "Send weekly trends",
            f"Weekly trend table ({len(surveillance_out.weekly_trends)} rows)",
        )

        # 5. Anomaly Agent -> Anomaly Agent (Detect unusual increases)
        anomaly_out = self.anomaly_agent.run(
            surveillance=surveillance_out,
            zscore_threshold=zscore_threshold,
        )
        record(
            "Anomaly Agent",
            "Anomaly Agent",
            "Detect unusual increases",
            f"Flagged {len(anomaly_out.flagged_weeks)} week(s) & {len(anomaly_out.flagged_area_records)} area spike(s)",
        )

        # 6. Anomaly Agent -> Investigation Agent
        record(
            "Anomaly Agent",
            "Investigation Agent",
            "Send flagged records",
            f"Highest severity: {anomaly_out.highest_severity}",
        )

        # 7. Investigation Agent -> Investigation Agent (Examine reporting patterns)
        investigation_out = self.investigation_agent.run(
            surveillance=surveillance_out,
            anomalies=anomaly_out,
        )
        record(
            "Investigation Agent",
            "Investigation Agent",
            "Examine reporting patterns",
            investigation_out.overall_assessment,
        )

        # 8. Investigation Agent -> Statistical Agent
        record(
            "Investigation Agent",
            "Statistical Agent",
            "Send investigation results",
            f"{len(investigation_out.findings)} classified finding(s)",
        )

        # 9. Statistical Agent -> Statistical Agent (Calculate statistics)
        stats_out = self.statistical_agent.run(
            surveillance=surveillance_out,
            investigation=investigation_out,
        )
        record(
            "Statistical Agent",
            "Statistical Agent",
            "Calculate statistics",
            f"Mean {stats_out.mean_weekly_cases:.1f}/wk, Trend: {stats_out.trend_direction} (p={stats_out.trend_p_value:.3f})",
        )

        # 10. Statistical Agent -> Report Agent
        record(
            "Statistical Agent",
            "Report Agent",
            "Send analysis results",
            "Descriptive, regression, concentration & YoY metrics ready",
        )

        # 11. Report Agent -> Report Agent (Generate report)
        report_out = self.report_agent.run(
            surveillance=surveillance_out,
            anomalies=anomaly_out,
            investigation=investigation_out,
            statistics=stats_out,
            save_to_storage=save_report,
        )
        record(
            "Report Agent",
            "Report Agent",
            "Generate report",
            f"Saved report: {report_out.markdown_path or 'in-memory'}",
        )

        # 12. Report Agent -> Dashboard
        record(
            "Report Agent",
            "Dashboard",
            "Return final report",
            report_out.title,
        )

        # 13. Dashboard -> User
        record(
            "Dashboard",
            "User",
            "Display results",
            "Alerts, visualizations, and report rendered",
        )

        return SurveillancePipelineResult(
            surveillance=surveillance_out,
            anomalies=anomaly_out,
            investigation=investigation_out,
            statistics=stats_out,
            report=report_out,
            sequence_log=sequence_log,
        )
