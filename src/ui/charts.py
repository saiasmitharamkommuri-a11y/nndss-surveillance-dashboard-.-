"""Plotly visualization builders for the Streamlit Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SEVERITY_COLORS = {
    "Critical": "#ef4444",
    "High": "#f97316",
    "Moderate": "#eab308",
    "Normal": "#38bdf8",
}


def build_weekly_trend_chart(enriched_weekly: pd.DataFrame, disease: str, year: int) -> go.Figure:
    """Build weekly cases time-series chart with rolling baseline and anomaly markers."""
    fig = go.Figure()
    if enriched_weekly.empty:
        fig.update_layout(title="No weekly data available", template="plotly_dark")
        return fig

    x_vals = enriched_weekly["mmwr_week"]

    # Rolling baseline line
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=enriched_weekly["rolling_mean"],
            mode="lines",
            name="Rolling Baseline",
            line=dict(color="#94a3b8", width=2, dash="dash"),
            hovertemplate="Week %{x}<br>Baseline: %{y:.1f}<extra></extra>",
        )
    )

    # Weekly reported cases
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=enriched_weekly["cases"],
            mode="lines+markers",
            name="Weekly Cases",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=6, color="#38bdf8"),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="Week %{x}<br>Cases: %{y:,.0f}<extra></extra>",
        )
    )

    # Highlight anomalous weeks
    anomalies = enriched_weekly[enriched_weekly["is_anomaly"]]
    if not anomalies.empty:
        for severity, color in SEVERITY_COLORS.items():
            if severity == "Normal":
                continue
            subset = anomalies[anomalies["severity"] == severity]
            if not subset.empty:
                fig.add_trace(
                    go.Scatter(
                        x=subset["mmwr_week"],
                        y=subset["cases"],
                        mode="markers",
                        name=f"{severity} Anomaly",
                        marker=dict(size=13, color=color, symbol="diamond", line=dict(width=1.5, color="#ffffff")),
                        customdata=subset["z_score"],
                        hovertemplate=(
                            f"<b>{severity} Anomaly</b><br>"
                            "Week %{x}<br>Cases: %{y:,.0f}<br>Z-Score: %{customdata:.2f}<extra></extra>"
                        ),
                    )
                )

    fig.update_layout(
        title=f"{disease} — Weekly Cases & Detected Anomalies (MMWR {year})",
        xaxis_title="MMWR Week",
        yaxis_title="Reported Cases",
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=420,
    )
    return fig


def build_zscore_chart(enriched_weekly: pd.DataFrame, threshold: float) -> go.Figure:
    """Build weekly Z-score bar chart with the detection threshold reference line."""
    fig = go.Figure()
    if enriched_weekly.empty:
        fig.update_layout(title="No Z-score data available", template="plotly_dark")
        return fig

    colors = [
        SEVERITY_COLORS.get(sev, "#38bdf8") if is_anom else "#334155"
        for sev, is_anom in zip(enriched_weekly["severity"], enriched_weekly["is_anomaly"])
    ]

    fig.add_trace(
        go.Bar(
            x=enriched_weekly["mmwr_week"],
            y=enriched_weekly["z_score"],
            marker_color=colors,
            name="Rolling Z-Score",
            hovertemplate="Week %{x}<br>Z-Score: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=threshold,
        line_dash="dot",
        line_color="#f97316",
        annotation_text=f"Threshold (Z = {threshold:.1f})",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Weekly Anomaly Z-Score Trajectory",
        xaxis_title="MMWR Week",
        yaxis_title="Rolling Z-Score",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=55, b=20),
        height=330,
    )
    return fig


def build_top_areas_chart(area_summary: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Build horizontal bar chart of top reporting areas by total cases."""
    if area_summary.empty:
        fig = go.Figure()
        fig.update_layout(title="No area summary available", template="plotly_dark")
        return fig

    top_df = area_summary.head(top_n).sort_values("total_cases", ascending=True)
    fig = px.bar(
        top_df,
        x="total_cases",
        y="reporting_area",
        orientation="h",
        color="total_cases",
        color_continuous_scale="Blues",
        labels={"total_cases": "Total Cases", "reporting_area": "Reporting Area"},
        title=f"Top {min(top_n, len(area_summary))} Reporting Areas by Case Volume",
        template="plotly_dark",
    )
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=55, b=20), height=380)
    return fig


def build_area_heatmap(filtered_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Build Reporting Area x MMWR Week heatmap for top reporting areas."""
    if filtered_df.empty:
        fig = go.Figure()
        fig.update_layout(title="No area-week matrix available", template="plotly_dark")
        return fig

    top_areas = (
        filtered_df.groupby("reporting_area")["current_week"]
        .sum()
        .nlargest(top_n)
        .index.tolist()
    )
    sub = filtered_df[filtered_df["reporting_area"].isin(top_areas)]
    pivot = sub.pivot_table(
        index="reporting_area",
        columns="mmwr_week",
        values="current_week",
        aggfunc="sum",
        fill_value=0.0,
    )
    pivot = pivot.loc[top_areas]

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels=dict(x="MMWR Week", y="Reporting Area", color="Cases"),
        title="Geographic & Temporal Activity Heatmap (Top Areas)",
        template="plotly_dark",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=55, b=20), height=380)
    return fig
