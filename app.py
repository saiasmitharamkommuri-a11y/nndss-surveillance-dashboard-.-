"""Layer 3: Application Layer — Streamlit Dashboard for NNDSS Multi-Agent Disease Surveillance."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agents import SurveillanceOrchestrator, SurveillancePipelineResult
from src.config import DEFAULT_DATASET_PATH, DEFAULT_ZSCORE_THRESHOLD
from src.data_processing import DataProcessingPipeline
from src.storage import StorageManager
from src.ui import (
    build_area_heatmap,
    build_top_areas_chart,
    build_weekly_trend_chart,
    build_zscore_chart,
)

st.set_page_config(
    page_title="NNDSS Multi-Agent Disease Surveillance",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEVERITY_BADGES = {
    "Critical": "🔴 Critical",
    "High": "🟠 High",
    "Moderate": "🟡 Moderate",
    "Normal": "🟢 Normal",
}


@st.cache_resource
def _get_storage() -> StorageManager:
    return StorageManager()


def _process_dataset(uploaded_file, storage: StorageManager):
    """Run Layer 1 (Data Processing Pipeline) on uploaded CSV or default dataset."""
    pipeline = DataProcessingPipeline(storage_manager=storage)
    if uploaded_file is not None:
        # Defer writing large uploaded CSVs (>10 MB) until requested so UI stays responsive
        file_size = getattr(uploaded_file, "size", 0) or 0
        should_persist = file_size <= 10 * 1024 * 1024
        return pipeline.run(uploaded_file, persist_csv=should_persist, dataset_label=Path(uploaded_file.name).stem)
    if DEFAULT_DATASET_PATH.exists():
        return pipeline.run(DEFAULT_DATASET_PATH, persist_csv=False)
    return None, None, None


def main() -> None:
    storage = _get_storage()

    st.title("🦠 NNDSS Multi-Agent Disease Surveillance Dashboard")
    st.caption(
        "4-Layer Architecture: Data Processing Layer → 5-Agent Intelligence Layer → "
        "Streamlit Application Layer → Storage Layer"
    )

    # ------------------------------------------------------------------
    # Sidebar: Dataset Upload + Disease Selection
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Dataset & Processing")
        uploaded_file = st.file_uploader(
            "Upload NNDSS Weekly CSV",
            type=["csv"],
            help="Leave empty to use the built-in NNDSS sample dataset.",
        )

        source_key = uploaded_file.name if uploaded_file is not None else "__default__"
        if st.session_state.get("processed_source_key") != source_key:
            with st.spinner("Running Data Processing Layer (Load → Clean → Validate)..."):
                processed_df, validation_report, saved_csv_path = _process_dataset(uploaded_file, storage)
                st.session_state["processed_source_key"] = source_key
                st.session_state["processed_df"] = processed_df
                st.session_state["validation_report"] = validation_report
                st.session_state["saved_csv_path"] = saved_csv_path
                st.session_state.pop("pipeline_result", None)
                st.session_state.pop("last_params", None)

        processed_df: pd.DataFrame | None = st.session_state.get("processed_df")
        validation_report = st.session_state.get("validation_report")
        saved_csv_path = st.session_state.get("saved_csv_path")

        if validation_report is not None:
            with st.expander("Data Validation Summary", expanded=False):
                st.write(f"**Valid Rows:** {validation_report.valid_rows:,} / {validation_report.total_rows:,}")
                st.write(f"**Diseases:** {validation_report.diseases_count}")
                st.write(f"**Reporting Areas:** {validation_report.areas_count}")
                st.write(f"**Years:** {', '.join(map(str, validation_report.years_available))}")
                st.write(f"**Suppressed Flag Rate:** {validation_report.missing_or_suppressed_rate:.1%}")
                if saved_csv_path:
                    st.caption(f"Saved processed CSV: `{Path(saved_csv_path).name}`")
                elif processed_df is not None and not processed_df.empty and uploaded_file is not None:
                    if st.button("💾 Save Processed CSV to Storage", use_container_width=True):
                        saved_path = storage.save_processed_csv(processed_df, prefix=Path(uploaded_file.name).stem)
                        st.session_state["saved_csv_path"] = saved_path
                        st.success(f"Saved `{saved_path.name}`")
                for warn in validation_report.warnings:
                    st.warning(warn)
                for err in validation_report.errors:
                    st.error(err)

        if processed_df is None or processed_df.empty or (validation_report and not validation_report.is_valid):
            st.error("No valid dataset loaded. Run `python scripts/generate_sample_data.py` or upload an NNDSS CSV.")
            st.stop()

        st.divider()
        st.header("2. Disease Selection")

        has_aggregates = "is_aggregate_area" in processed_df.columns and bool(processed_df["is_aggregate_area"].any())
        exclude_aggregates = False
        if has_aggregates:
            exclude_aggregates = st.checkbox(
                "Exclude National/Regional Rollups (e.g. TOTAL, US RESIDENTS)",
                value=True,
                help="Prevents double-counting when summing across states in CDC NNDSS exports.",
            )

        analysis_df = (
            processed_df[~processed_df["is_aggregate_area"]]
            if (has_aggregates and exclude_aggregates)
            else processed_df
        )
        if analysis_df.empty:
            analysis_df = processed_df

        diseases = sorted(analysis_df["disease"].unique().tolist())
        selected_disease = st.selectbox("Select Disease", diseases, index=0)

        disease_years = sorted(
            analysis_df.loc[analysis_df["disease"] == selected_disease, "mmwr_year"].unique().tolist(),
            reverse=True,
        )
        selected_year = st.selectbox("Reporting Year (MMWR)", disease_years, index=0)

        areas_for_selection = sorted(
            analysis_df.loc[
                (analysis_df["disease"] == selected_disease) & (analysis_df["mmwr_year"] == selected_year),
                "reporting_area",
            ]
            .unique()
            .tolist()
        )
        selected_area = st.selectbox("Reporting Area", ["All Areas"] + areas_for_selection, index=0)

        zscore_threshold = st.slider(
            "Anomaly Z-Score Threshold",
            min_value=1.5,
            max_value=4.0,
            value=float(DEFAULT_ZSCORE_THRESHOLD),
            step=0.1,
            help="Lower values increase anomaly sensitivity.",
        )

        save_report_flag = st.checkbox("Save Generated Report to Storage", value=True)
        run_clicked = st.button("🚀 Run Surveillance Agents", type="primary", use_container_width=True)

    # Determine whether to execute pipeline (button click, missing result, or changed selection)
    current_params = (source_key, selected_disease, selected_year, selected_area, zscore_threshold, exclude_aggregates)
    should_run = (
        run_clicked
        or ("pipeline_result" not in st.session_state)
        or (st.session_state.get("last_params") != current_params)
    )

    if should_run:
        orchestrator = SurveillanceOrchestrator(storage_manager=storage)
        with st.status("Executing 5-Agent Surveillance Pipeline...", expanded=False) as status:
            def _on_step(ev):
                status.write(f"**Step {ev.step}.** `{ev.sender}` → `{ev.receiver}`: *{ev.message}* — {ev.detail}")

            result = orchestrator.run(
                processed_df=analysis_df,
                disease=selected_disease,
                reporting_year=int(selected_year),
                reporting_area=selected_area,
                zscore_threshold=zscore_threshold,
                save_report=save_report_flag and run_clicked,
                on_step=_on_step,
            )
            status.update(label="Multi-Agent Surveillance Analysis Complete", state="complete")

        st.session_state["pipeline_result"] = result
        st.session_state["last_params"] = current_params

    result: SurveillancePipelineResult = st.session_state["pipeline_result"]
    surv = result.surveillance
    anom = result.anomalies
    inv = result.investigation
    stats = result.statistics
    rep = result.report

    # ------------------------------------------------------------------
    # Top KPI Strip
    # ------------------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    yoy_delta = f"{stats.yoy_pct_change:+.1f}% vs {stats.prior_year}" if stats.yoy_pct_change is not None else None
    col1.metric("Total Reported Cases", f"{stats.total_cases:,.0f}", delta=yoy_delta)
    col2.metric("Observed Weeks / Areas", f"{surv.weeks_observed} wks / {surv.areas_observed} areas")
    col3.metric("Alert Status", SEVERITY_BADGES.get(anom.highest_severity, anom.highest_severity))
    col4.metric("Flagged Anomaly Weeks", f"{len(anom.flagged_weeks)}", delta=f"{len(anom.flagged_area_records)} area spikes", delta_color="off")
    col5.metric("Weekly Trend", stats.trend_direction, delta=f"{stats.trend_slope:+.2f} cases/wk")

    # ------------------------------------------------------------------
    # 4 Main Application Layer Tabs
    # ------------------------------------------------------------------
    tab_alerts, tab_trends, tab_reports, tab_sequence = st.tabs(
        [
            "🚨 Anomaly Alerts",
            "📈 Trend Visualizations",
            "📄 Generated Reports & Storage",
            "🔄 Agent Sequence Trace",
        ]
    )

    with tab_alerts:
        st.subheader("Anomaly Alerts & Investigation Findings")
        st.info(inv.overall_assessment)

        c1, c2, c3 = st.columns(3)
        c1.metric("Confirmed / Sustained Surges", inv.confirmed_surges_count)
        c2.metric("Localized Outbreak Clusters", inv.localized_clusters_count)
        c3.metric("Potential Reporting Artifacts", inv.potential_artifacts_count)

        if not anom.flagged_weeks:
            st.success("No anomalous weekly spikes detected for this selection.")
        else:
            finding_lookup = {f.mmwr_week: f for f in inv.findings}
            alert_rows = []
            for fw in anom.flagged_weeks:
                f = finding_lookup.get(fw.mmwr_week)
                alert_rows.append(
                    {
                        "MMWR Week": fw.year_week,
                        "Cases": fw.cases,
                        "Baseline Mean": fw.baseline_mean,
                        "Above Baseline (%)": fw.pct_above_baseline,
                        "Z-Score": fw.z_score,
                        "Severity": SEVERITY_BADGES.get(fw.severity, fw.severity),
                        "Classification": f.classification if f else "Unclassified",
                        "Confidence (%)": f.confidence if f else 0,
                        "Dominant Areas": ", ".join(f.dominant_areas) if f else "",
                    }
                )
            st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)

            st.markdown("#### Detailed Investigation Narratives")
            for f in inv.findings:
                badge = SEVERITY_BADGES.get(f.severity, f.severity)
                with st.expander(f"{f.year_week} | {badge} | {f.classification} ({f.confidence}% confidence)", expanded=True):
                    st.write(f.narrative)
                    st.caption(
                        f"Contributing areas: {f.contributing_areas_count} | "
                        f"Persistence window: {f.persistence_weeks} week(s) | "
                        f"Top area share: {f.top_area_share_pct:.1f}% | "
                        f"Dominant areas: {', '.join(f.dominant_areas) or 'N/A'}"
                    )

        st.markdown("#### Area-Level Spike Alerts")
        if anom.flagged_area_records:
            area_df = pd.DataFrame([r.model_dump() for r in anom.flagged_area_records])
            area_df["severity"] = area_df["severity"].map(lambda s: SEVERITY_BADGES.get(s, s))
            st.dataframe(area_df, use_container_width=True, hide_index=True)
        else:
            st.write("No individual reporting-area spikes exceeded thresholds.")

    with tab_trends:
        st.subheader("Weekly Surveillance & Geographic Trend Visualizations")
        st.plotly_chart(
            build_weekly_trend_chart(anom.enriched_weekly_trends, surv.disease, surv.reporting_year),
            use_container_width=True,
        )

        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                build_zscore_chart(anom.enriched_weekly_trends, anom.zscore_threshold),
                use_container_width=True,
            )
        with right:
            st.plotly_chart(
                build_top_areas_chart(surv.area_summary),
                use_container_width=True,
            )

        st.plotly_chart(build_area_heatmap(surv.filtered_df), use_container_width=True)

        with st.expander("View Weekly Trend Data Table"):
            st.dataframe(anom.enriched_weekly_trends, use_container_width=True, hide_index=True)

    with tab_reports:
        st.subheader("Generated Surveillance Report")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Download Markdown Report (.md)",
            data=rep.markdown_report,
            file_name=f"{surv.disease.lower().replace(' ', '_')}_{surv.reporting_year}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Download JSON Report (.json)",
            data=json.dumps(rep.payload, indent=2, default=str),
            file_name=f"{surv.disease.lower().replace(' ', '_')}_{surv.reporting_year}_report.json",
            mime="application/json",
            use_container_width=True,
        )

        if rep.markdown_path:
            st.success(f"Report persisted to Storage Layer: `{rep.markdown_path}`")

        st.markdown(rep.markdown_report)

        st.divider()
        st.subheader("Layer 4: Storage Layer Archive")
        stor_col1, stor_col2 = st.columns(2)

        with stor_col1:
            st.markdown("##### Stored Generated Reports")
            reports_list = storage.list_reports()
            if reports_list:
                st.dataframe(pd.DataFrame(reports_list)[["filename", "size_kb", "modified_at"]], use_container_width=True, hide_index=True)
                chosen_report = st.selectbox(
                    "Preview stored report",
                    [r["filename"] for r in reports_list],
                    index=0,
                )
                chosen_path = next(r["path"] for r in reports_list if r["filename"] == chosen_report)
                with st.expander(f"Preview: {chosen_report}"):
                    st.markdown(storage.load_report_markdown(chosen_path))
            else:
                st.caption("No saved reports yet. Click 'Run Surveillance Agents' with 'Save Generated Report' checked.")

        with stor_col2:
            st.markdown("##### Stored Processed CSV Files")
            csv_list = storage.list_processed_csvs()
            if csv_list:
                st.dataframe(pd.DataFrame(csv_list)[["filename", "size_kb", "modified_at"]], use_container_width=True, hide_index=True)
            else:
                st.caption("No uploaded CSVs persisted yet. Upload a custom CSV to persist cleaned datasets here.")

    with tab_sequence:
        st.subheader("Multi-Agent Sequence Execution Log")
        st.caption("Exact runtime trace of the Sequence Diagram interactions across Dashboard and all 5 Agents.")
        seq_df = pd.DataFrame([ev.model_dump() for ev in result.sequence_log])
        st.dataframe(seq_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
