"""Plotly visualizations for Subject-wise, Correlation, Trend, and At-Risk views.

PS2 variable names used: μ (mean), σ (std dev), z (z-score), r (Pearson corr), b (OLS slope), R (R²),
w (risk weight), τ (score threshold), A_min (min attendance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import compute_linear_trend, compute_pearson_correlation, compute_z_scores

RISK_COLORS = {
    "High Risk": "#EF4444",
    "Moderate Risk": "#F59E0B",
    "On Track": "#10B981",
}


def plot_subject_mean_variance(subject_stats: pd.DataFrame) -> go.Figure:
    """Bar chart of subject-wise mean marks with +/- 1 std dev error bars."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=subject_stats["subject"],
            y=subject_stats["mean_marks"],
            error_y=dict(type="data", array=subject_stats["std_marks"], visible=True, color="#64748B"),
            text=subject_stats["mean_marks"].apply(lambda v: f"{v:.1f}"),
            textposition="outside",
            marker_color="#3B82F6",
            name="Mean Marks (± 1 Std Dev)",
            customdata=subject_stats[["variance_marks", "pass_rate_pct"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Mean: %{y:.2f}<br>"
                "Variance (s²): %{customdata[0]:.2f}<br>"
                "Pass Rate: %{customdata[1]:.1f}%<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=50, line_dash="dash", line_color="#EF4444", annotation_text="Pass Threshold (50)")
    fig.update_layout(
        title="Subject-Wise Mean Marks (±1 Standard Deviation)",
        xaxis_title="Subject",
        yaxis_title="Marks (0–100)",
        yaxis_range=[0, 108],
        template="plotly_white",
        height=400,
    )
    return fig


def plot_subject_distributions(df: pd.DataFrame) -> go.Figure:
    """Box plot displaying spread, median, and variance per subject."""
    fig = px.box(
        df,
        x="subject",
        y="marks",
        color="subject",
        points="outliers",
        title="Subject-Wise Score Distribution & Spread",
        labels={"subject": "Subject", "marks": "Marks (0–100)"},
        template="plotly_white",
    )
    fig.update_layout(showlegend=False, height=400, yaxis_range=[0, 105])
    return fig


def plot_attendance_vs_marks(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of Attendance vs Marks with OLS regression line & Pearson r."""
    trend = compute_linear_trend(df["attendance_pct"], df["marks"])
    r_val = compute_pearson_correlation(df["attendance_pct"], df["marks"])

    fig = px.scatter(
        df,
        x="attendance_pct",
        y="marks",
        color="subject",
        opacity=0.72,
        hover_data=["student_name", "assessment"],
        title=f"Attendance vs Marks Correlation (Pearson r = {r_val:.3f})",
        labels={"attendance_pct": "Attendance (%)", "marks": "Marks (0–100)", "subject": "Subject"},
        template="plotly_white",
    )

    x_line = np.linspace(df["attendance_pct"].min(), df["attendance_pct"].max(), 50)
    y_line = trend.predict(x_line)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=f"OLS Fit (y = {trend.slope:.2f}x + {trend.intercept:.1f})",
            line=dict(color="#F97316", width=3, dash="dash"),
        )
    )
    fig.update_layout(
        height=440,
        yaxis_range=[0, 105],
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
        margin=dict(t=60, b=95, l=45, r=20),
    )
    return fig


def plot_subject_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap of inter-subject Pearson correlations."""
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Subject-to-Subject Pearson Correlation Matrix",
        template="plotly_white",
    )
    fig.update_layout(height=420)
    return fig


def plot_cohort_linear_trend(trend_df: pd.DataFrame) -> go.Figure:
    """Plot assessment-over-assessment cohort mean marks and OLS linear trend."""
    trend = compute_linear_trend(trend_df["assessment_order"], trend_df["mean_marks"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend_df["assessment"],
            y=trend_df["mean_marks"],
            mode="lines+markers",
            name="Cohort Mean",
            line=dict(color="#3B82F6", width=3),
            marker=dict(size=10),
            hovertemplate="%{x}<br>Mean: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend_df["assessment"],
            y=trend_df["linear_trend_marks"],
            mode="lines",
            name=f"OLS Trend (m={trend.slope:+.2f}, R²={trend.r_squared:.2f})",
            line=dict(color="#EF4444", width=2.5, dash="dash"),
        )
    )
    fig.update_layout(
        title=dict(text="Cohort Assessment Linear Trend", y=0.98, yanchor="top"),
        xaxis_title="Assessment Sequence",
        yaxis_title="Mean Marks",
        yaxis_range=[max(0, float(trend_df["mean_marks"].min()) - 12), min(102, float(trend_df["mean_marks"].max()) + 12)],
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=155, b=75, l=45, r=20),
    )
    return fig


def plot_subject_trends(df: pd.DataFrame) -> go.Figure:
    """Multi-line chart of subject mean marks across sequential assessments."""
    subj_trend = (
        df.groupby(["assessment_order", "assessment", "subject"], as_index=False)["marks"]
        .mean()
        .sort_values("assessment_order")
    )
    subj_trend["marks"] = subj_trend["marks"].round(2)

    fig = px.line(
        subj_trend,
        x="assessment",
        y="marks",
        color="subject",
        markers=True,
        title="Subject-Wise Assessment Trends",
        labels={"assessment": "Assessment", "marks": "Mean Marks", "subject": "Subject"},
        template="plotly_white",
    )
    fig.update_layout(
        title=dict(y=0.98, yanchor="top"),
        height=480,
        yaxis_range=[25, 100],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text=""),
        margin=dict(t=155, b=75, l=45, r=20),
    )
    return fig


def plot_student_trajectory(df: pd.DataFrame, student_name: str) -> go.Figure:
    """Individual student's assessment average + personal linear trendline vs cohort mean."""
    stu_df = df[df["student_name"] == student_name]
    stu_avg = (
        stu_df.groupby(["assessment_order", "assessment"], as_index=False)["marks"]
        .mean()
        .sort_values("assessment_order")
    )
    cohort_avg = (
        df.groupby(["assessment_order", "assessment"], as_index=False)["marks"]
        .mean()
        .sort_values("assessment_order")
    )

    trend = compute_linear_trend(stu_avg["assessment_order"], stu_avg["marks"])
    stu_avg["trend_line"] = stu_avg["assessment_order"].apply(lambda x: float(trend.predict(x)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stu_avg["assessment"],
            y=stu_avg["marks"],
            mode="lines+markers+text",
            text=stu_avg["marks"].apply(lambda v: f"{v:.1f}"),
            textposition="top center",
            name=f"{student_name} Mean",
            line=dict(color="#2563EB", width=3),
            marker=dict(size=10),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stu_avg["assessment"],
            y=stu_avg["trend_line"],
            mode="lines",
            name=f"Student Linear Trend (m={trend.slope:+.2f}, R²={trend.r_squared:.2f})",
            line=dict(color="#F97316", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cohort_avg["assessment"],
            y=cohort_avg["marks"],
            mode="lines",
            name="Cohort Average",
            line=dict(color="#94A3B8", width=2, dash="dot"),
        )
    )
    fig.update_layout(
        title=f"Performance Trajectory: {student_name}",
        xaxis_title="Assessment",
        yaxis_title="Average Marks",
        yaxis_range=[0, 105],
        template="plotly_white",
        height=390,
    )
    return fig


def plot_risk_quadrant(
    risk_df: pd.DataFrame,
    marks_threshold: float,
    attendance_threshold: float,
) -> go.Figure:
    """Scatter quadrant plot showing At-Risk students by Attendance vs Mean Marks."""
    fig = px.scatter(
        risk_df,
        x="mean_attendance",
        y="mean_marks",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        size="std_marks",
        hover_name="student_name",
        hover_data={
            "student_id": True,
            "mean_marks": ":.1f",
            "mean_attendance": ":.1f",
            "trend_slope": ":+.2f",
            "risk_flags": True,
            "std_marks": ":.1f",
        },
        title="At-Risk Student Quadrant (Bubble Size = Score Std Dev)",
        labels={
            "mean_attendance": "Mean Attendance (%)",
            "mean_marks": "Mean Marks",
            "risk_level": "Risk Tier",
        },
        template="plotly_white",
    )
    fig.add_vline(
        x=attendance_threshold,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Att. Cutoff ({attendance_threshold:.0f}%)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=marks_threshold,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Marks Cutoff ({marks_threshold:.0f})",
        annotation_position="bottom right",
    )
    fig.update_layout(
        height=440,
        xaxis_range=[35, 102],
        yaxis_range=[15, 102],
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title_text=""),
        margin=dict(t=55, b=85, l=45, r=20),
    )
    return fig


def plot_risk_distribution(risk_df: pd.DataFrame) -> go.Figure:
    """Donut chart summarizing counts of High Risk, Moderate Risk, and On Track students."""
    counts = risk_df["risk_level"].value_counts().reset_index()
    counts.columns = ["risk_level", "count"]
    fig = px.pie(
        counts,
        names="risk_level",
        values="count",
        hole=0.52,
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        title="Cohort Risk Distribution",
        template="plotly_white",
    )
    fig.update_layout(height=420)
    return fig


def plot_attendance_performance_analysis(
    df: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> go.Figure:
    """Dedicated Attendance vs Academic Performance chart (PS2 variable: r, b, R, z, A_min).

    4-panel figure:
      Top-left  : Scatter (A vs marks) per student mean, colored by risk, OLS line shown
      Top-right : Binned attendance groups → mean marks bar (shows non-linear saturation)
      Bottom-left : z-score distribution histogram of student mean marks
      Bottom-right: Attendance vs z-score scatter (shows how z varies with A)
    """
    # ── Student-level aggregate: one row per student ──────────────────────────
    stu = (
        df.groupby(["student_id", "student_name"], as_index=False)
        .agg(
            A=("attendance_pct", "mean"),        # A — mean attendance
            mu_i=("marks", "mean"),              # μ_i — student mean marks
            sigma_i=("marks", "std"),            # σ_i — student std dev
        )
    )
    stu = stu.merge(
        risk_df[["student_id", "risk_level", "z_score"]],
        on="student_id",
        how="left",
    )

    # z-score from analytics (pre-computed against cohort distribution)
    z_col = stu["z_score"].fillna(0.0)

    # OLS fit: b, R  (over student means)
    trend = compute_linear_trend(stu["A"], stu["mu_i"])
    r_val = compute_pearson_correlation(stu["A"], stu["mu_i"])
    x_fit = np.linspace(float(stu["A"].min()), float(stu["A"].max()), 80)
    y_fit = trend.predict(x_fit)

    # Attendance bins for bar chart
    bins = [0, 60, 70, 75, 80, 85, 90, 101]
    labels = ["<60", "60–70", "70–75", "75–80", "80–85", "85–90", "≥90"]
    stu["att_bin"] = pd.cut(stu["A"], bins=bins, labels=labels, right=False)
    bin_means = stu.groupby("att_bin", observed=True)["mu_i"].mean().reset_index()

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"Student Attendance (A) vs Mean Marks (μ)  |  r = {r_val:.3f},  b = {trend.slope:+.3f},  R² = {trend.r_squared:.3f}",
            "Attendance Bands vs Mean Marks",
            "z-score Distribution of Student Mean Marks",
            "Attendance (A) vs z-score",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    # ── Panel 1: Scatter A vs μ, coloured by risk, OLS line ──────────────────
    for risk_level, color in RISK_COLORS.items():
        sub = stu[stu["risk_level"] == risk_level]
        fig.add_trace(
            go.Scatter(
                x=sub["A"],
                y=sub["mu_i"],
                mode="markers",
                name=risk_level,
                marker=dict(color=color, size=10, opacity=0.82, line=dict(width=1, color="white")),
                text=sub["student_name"],
                customdata=sub[["sigma_i", "z_score"]],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "A = %{x:.1f}%<br>"
                    "μ = %{y:.1f}<br>"
                    "σ = %{customdata[0]:.1f}<br>"
                    "z = %{customdata[1]:.2f}<extra></extra>"
                ),
                legendgroup=risk_level,
                showlegend=True,
            ),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=x_fit,
            y=y_fit,
            mode="lines",
            name=f"OLS: μ̂ = {trend.slope:+.2f}·A + {trend.intercept:.1f}",
            line=dict(color="#F97316", width=2.5, dash="dash"),
            showlegend=True,
        ),
        row=1, col=1,
    )

    # ── Panel 2: Attendance bands bar ────────────────────────────────────────
    fig.add_trace(
        go.Bar(
            x=bin_means["att_bin"].astype(str),
            y=bin_means["mu_i"].round(1),
            text=bin_means["mu_i"].round(1),
            textposition="outside",
            marker_color="#3B82F6",
            name="Mean μ per Band",
            showlegend=False,
        ),
        row=1, col=2,
    )

    # ── Panel 3: z-score histogram ────────────────────────────────────────────
    fig.add_trace(
        go.Histogram(
            x=z_col,
            nbinsx=12,
            marker_color="#8B5CF6",
            opacity=0.78,
            name="z-score dist.",
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#64748B", row=2, col=1)
    fig.add_vline(x=-1, line_dash="dot", line_color="#EF4444", annotation_text="z = -1", row=2, col=1)
    fig.add_vline(x=1, line_dash="dot", line_color="#10B981", annotation_text="z = +1", row=2, col=1)

    # ── Panel 4: A vs z scatter ───────────────────────────────────────────────
    for risk_level, color in RISK_COLORS.items():
        sub = stu[stu["risk_level"] == risk_level]
        fig.add_trace(
            go.Scatter(
                x=sub["A"],
                y=sub["z_score"],
                mode="markers",
                name=risk_level,
                marker=dict(color=color, size=9, opacity=0.80),
                text=sub["student_name"],
                hovertemplate="<b>%{text}</b><br>A = %{x:.1f}%<br>z = %{y:.2f}<extra></extra>",
                legendgroup=risk_level,
                showlegend=False,
            ),
            row=2, col=2,
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#64748B", row=2, col=2)

    fig.update_layout(
        title=dict(text="Attendance vs Academic Performance — PS2 Correlation Analysis (r, b, R², z)", font_size=15),
        template="plotly_white",
        height=720,
        legend=dict(orientation="v", x=1.01, y=1.0, traceorder="normal"),
        margin=dict(t=100, b=50, l=55, r=160),
    )

    # Axis labels
    fig.update_xaxes(title_text="Attendance A (%)", row=1, col=1)
    fig.update_yaxes(title_text="Mean Marks μ", row=1, col=1)
    fig.update_xaxes(title_text="Attendance Band", row=1, col=2)
    fig.update_yaxes(title_text="Mean Marks μ", row=1, col=2, range=[0, 105])
    fig.update_xaxes(title_text="z-score  z = (μᵢ − μ) / σ", row=2, col=1)
    fig.update_yaxes(title_text="Student Count", row=2, col=1)
    fig.update_xaxes(title_text="Attendance A (%)", row=2, col=2)
    fig.update_yaxes(title_text="z-score", row=2, col=2)

    return fig
