"""PS2: AI-Powered Student Performance Analytics — Interactive Python Web App."""

from __future__ import annotations

import csv
import html
import io
import zipfile

import pandas as pd
import plotly.io as pio
import streamlit as st

from src.ai_summary import generate_cohort_ai_summary, generate_student_narrative
from src.analytics import (
    compute_assessment_trend_table,
    compute_cohort_kpis,
    compute_student_risk_table,
    compute_subject_correlation_matrix,
    compute_subject_stats,
    extract_remark_keywords,
    interpret_correlation,
)
from src.charts import (
    plot_attendance_performance_analysis,
    plot_attendance_vs_marks,
    plot_cohort_linear_trend,
    plot_risk_distribution,
    plot_risk_quadrant,
    plot_student_trajectory,
    plot_subject_correlation_heatmap,
    plot_subject_distributions,
    plot_subject_mean_variance,
    plot_subject_trends,
)
from src.data_generator import generate_synthetic_dataset, validate_uploaded_dataframe

st.set_page_config(
    page_title="AI-Powered Student Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .banner-box {
        background-color: rgba(37, 99, 235, 0.12);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-left: 5px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
        color: inherit;
    }
    .summary-card {
        background-color: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        color: inherit;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Plain column name -> symbol-labelled column name (used only for display/export)
RISK_LABELS = {
    "mean_marks": "μ (mean_marks)",
    "std_marks": "σ (std_marks)",
    "mean_attendance": "mean_attendance (A)",
    "trend_slope": "b (trend_slope)",
    "trend_r2": "R (trend_r2)",
    "risk_score": "risk_score (w·flags)",
}

RISK_DISPLAY_COLS = [
    "student_id", "student_name",
    "μ (mean_marks)", "σ (std_marks)", "z_score",
    "mean_attendance (A)", "b (trend_slope)", "R (trend_r2)",
    "risk_score (w·flags)", "at_risk_flag", "risk_level", "risk_flags",
    "weakest_subject", "strongest_subject",
]


def _style_risk_level(val: str) -> str:
    if val == "High Risk":
        return "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
    if val == "Moderate Risk":
        return "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
    return "background-color: #D1FAE5; color: #065F46; font-weight: 600;"


def _style_column(df: pd.DataFrame, func, subset: list[str]):
    """Styler.map exists in pandas >= 2.1; older versions use applymap."""
    styler = df.style
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    return styler.applymap(func, subset=subset)


def _label_risk_columns(risk_df: pd.DataFrame) -> pd.DataFrame:
    """Add symbol-labelled column names without breaking if they already exist."""
    rename = {
        old: new
        for old, new in RISK_LABELS.items()
        if old in risk_df.columns and new not in risk_df.columns
    }
    return risk_df.rename(columns=rename)


def _get(row: pd.Series, names: tuple[str, ...], default=0.0):
    """Return the first available field from a row (handles plain or labelled names)."""
    for n in names:
        if n in row.index:
            return row[n]
    return default


def _build_export_zip(
    df: pd.DataFrame,
    kpis: dict,
    subject_stats: pd.DataFrame,
    trend_table: pd.DataFrame,
    risk_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    themes_df: pd.DataFrame,
    marks_cutoff: float,
    att_cutoff: float,
) -> bytes:
    """Build a ZIP bundle with analytics summary tables (CSV) and chart images (PNG/HTML)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # ── 1. Cohort KPI Summary Table ───────────────────────────────────────
        kpi_rows = [
            ("Metric", "PS2 Variable", "Value"),
            ("Total Students", "n", str(kpis["total_students"])),
            ("Total Assessment Records", "—", str(kpis["total_records"])),
            ("Cohort Mean Marks", "μ", str(kpis["mu"])),
            ("Cohort Std Dev", "σ", str(kpis["sigma"])),
            ("Sample Variance (Marks)", "σ²", str(kpis["var_marks_sample"])),
            ("Mean Attendance", "A̅", str(kpis["mean_attendance"])),
            ("Attendance Variance", "σ²_A", str(kpis["var_attendance"])),
            ("Pearson Corr (Attendance vs Marks)", "r", str(kpis["r"])),
            ("OLS Trend Slope", "b", str(kpis["b"])),
            ("OLS Trend Intercept", "intercept", str(round(kpis["cohort_trend_intercept"], 4))),
            ("R² (Coefficient of Determination)", "R", str(kpis["R"])),
            ("Pass Rate", "%", str(kpis["pass_rate_pct"]) + "%"),
        ]
        kpi_buf = io.StringIO()
        csv.writer(kpi_buf, lineterminator="\n").writerows(kpi_rows)
        zf.writestr("tables/01_cohort_kpi_summary.csv", kpi_buf.getvalue())

        # ── 2. Subject-Wise Analytics Table ───────────────────────────────────
        subj_cols = [
            "subject", "mean_marks", "variance_marks", "std_marks",
            "min_marks", "max_marks", "mean_attendance",
            "att_marks_corr", "trend_slope", "trend_r2", "pass_rate_pct",
        ]
        subj_export = subject_stats[[c for c in subj_cols if c in subject_stats.columns]].rename(
            columns={
                "mean_marks": "μ (mean_marks)",
                "variance_marks": "σ² (variance)",
                "std_marks": "σ (std_dev)",
                "att_marks_corr": "r (att_marks_corr)",
                "trend_slope": "b (trend_slope)",
                "trend_r2": "R (trend_r2)",
            }
        )
        zf.writestr("tables/02_subject_wise_analytics.csv", subj_export.to_csv(index=False))

        # ── 3. Assessment Trend Table ─────────────────────────────────────────
        trend_cols = [
            "assessment_order", "assessment", "mean_marks",
            "variance_marks", "std_marks", "mean_attendance", "linear_trend_marks",
        ]
        trend_export = trend_table[[c for c in trend_cols if c in trend_table.columns]].rename(
            columns={
                "mean_marks": "μ (mean_marks)",
                "variance_marks": "σ² (variance)",
                "std_marks": "σ (std_dev)",
                "linear_trend_marks": "ŷ (OLS_trend)",
            }
        )
        zf.writestr("tables/03_assessment_trend_table.csv", trend_export.to_csv(index=False))

        # ── 4. Student Risk & Performance Table ───────────────────────────────
        labelled_risk = _label_risk_columns(risk_df)
        risk_export = labelled_risk[[c for c in RISK_DISPLAY_COLS if c in labelled_risk.columns]]
        zf.writestr("tables/04_student_risk_performance_table.csv", risk_export.to_csv(index=False))

        # ── 5. Subject Correlation Matrix ─────────────────────────────────────
        zf.writestr("tables/05_subject_correlation_matrix.csv", corr_matrix.to_csv())

        # ── 6. Remark Theme Frequency ─────────────────────────────────────────
        zf.writestr("tables/06_remark_theme_frequency.csv", themes_df.to_csv(index=False))

        # ── 7. Attendance vs Performance Student Table ────────────────────────
        att_perf = (
            df.groupby(["student_id", "student_name"], as_index=False)
            .agg(
                mean_attendance_A=("attendance_pct", "mean"),
                mu_mean_marks=("marks", "mean"),
                sigma_std_marks=("marks", "std"),
            )
            .merge(
                risk_df[["student_id", "z_score", "at_risk_flag", "risk_level"]],
                on="student_id", how="left",
            )
        )
        for col in ("mean_attendance_A", "mu_mean_marks", "sigma_std_marks"):
            att_perf[col] = att_perf[col].round(2)
        att_perf = att_perf.rename(columns={
            "mean_attendance_A": "A (mean_attendance)",
            "mu_mean_marks": "μ (mean_marks)",
            "sigma_std_marks": "σ (std_marks)",
        })
        zf.writestr("tables/07_attendance_vs_performance_table.csv", att_perf.to_csv(index=False))

        # ── 8. Symbol → Code → Chart → JSON → Test Mapping Table ─────────────
        symbol_map = (
            "Symbol,In code (Python),Python type,Module,Appears in output as,Checked by\n"
            "x_ijt,df[\"marks\"],Series[float],data_loader,bar and scatter charts,range 0–100; no nulls\n"
            "a_ij,df[\"attendance_pct\"],Series[float],data_loader,scatter x-axis,range 0–100\n"
            "n,len(df.student_id.unique()),int,data_loader,\"footnote 'n = ...' in KPI row\",≥ 30 or refuse\n"
            "μ_j σ_j,compute_subject_stats(df),dict[str float],analytics,\"subject_means — Tab 1 bar chart\",equals hand value on fixture\n"
            "z_ij,compute_z_scores(df),Series[float],analytics,heat-map / z-score histogram Tab 3,mean ≈ 0  SD ≈ 1\n"
            "r_j,compute_pearson_correlation(att marks),tuple[float float float],analytics,\"'correlation' + CI — Tab 1 scatter\",in [−1 1]; CI contains r\n"
            "b_i R²,compute_linear_trend(series),tuple[float float],analytics,trend line on chart — Tab 2,rising fixture → b > 0\n"
            "w τ A_min,marks_cutoff / att_cutoff / w sliders,float,config (sidebar),README justification — Tab 6 formula,weights sum to 1\n"
            "R_i,compute_student_risk_table(df),Series[float],analytics,ranked at-risk table — Tab 4,in [0 1]\n"
            "flag_i,at_risk_flag column in risk_df,Series[bool],analytics,\"at_risk.csv 'n_at_risk' in KPI\",precision and recall vs the generating rule\n"
        )
        zf.writestr("tables/08_symbol_to_code_mapping.csv", symbol_map)

        # ── 9. Variable Kind → Software Bridge Table ──────────────────────────
        bridge = (
            "Variable kind,Symbols,Becomes in software,PS2 example,Which module owns it\n"
            "Structural,\"n, k, T\",Shape checks and validation rules,\"'refuse to run with fewer than 30 students'\",data_loader (data_generator.py)\n"
            "Input,\"x, a\",\"Dataset columns, function arguments, cleaning rules\",\"marks attendance columns; range asserts\",data_loader (data_generator.py)\n"
            "Derived,\"μ, σ, z, r, b\",\"Pure functions — same input, same output, no side effects\",\"compute_subject_stats() compute_linear_trend()\",analytics (analytics.py)\n"
            "Parameter,\"w, τ, A_min\",\"Named constants in one config place, never scattered literals\",config.W  config.TAU  sidebar sliders,analytics (shared / sidebar)\n"
            "Output,\"flag, JSON\",\"Return values, chart axes, JSON keys, report fields\",\"report.json keys; the at-risk table; at_risk_flag column\",report & LLM client (ai_summary.py)\n"
        )
        zf.writestr("tables/09_variable_kind_bridge.csv", bridge)

        # ── Charts (PNG if kaleido is installed, otherwise interactive HTML) ──
        charts_to_export = {
            "charts/chart_01_subject_mean_variance": plot_subject_mean_variance(subject_stats),
            "charts/chart_02_subject_distributions": plot_subject_distributions(df),
            "charts/chart_03_attendance_vs_marks": plot_attendance_vs_marks(df),
            "charts/chart_04_cohort_linear_trend": plot_cohort_linear_trend(trend_table),
            "charts/chart_05_subject_trends": plot_subject_trends(df),
            "charts/chart_06_risk_quadrant": plot_risk_quadrant(risk_df, marks_cutoff, att_cutoff),
            "charts/chart_07_risk_distribution": plot_risk_distribution(risk_df),
            "charts/chart_08_attendance_performance_analysis": plot_attendance_performance_analysis(df, risk_df),
        }
        if len(subject_stats) >= 2:
            charts_to_export["charts/chart_09_subject_correlation_heatmap"] = (
                plot_subject_correlation_heatmap(corr_matrix)
            )

        for base_path, fig in charts_to_export.items():
            try:
                png_bytes = pio.to_image(fig, format="png", width=1200, height=700, scale=2)
                zf.writestr(base_path + ".png", png_bytes)
            except Exception:
                # kaleido missing or failed -> fall back to interactive HTML
                try:
                    html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
                    zf.writestr(base_path + ".html", html_bytes)
                except Exception as e:
                    st.warning(f"Could not export {base_path}: {e}")

    return buf.getvalue()  # .read() would return b"" because the stream is at EOF


@st.cache_data(show_spinner=False)
def _cached_synthetic(num_students: int, seed: int) -> pd.DataFrame:
    return generate_synthetic_dataset(num_students=num_students, seed=seed)


def main() -> None:
    st.title("📊 AI-Powered Student Performance Analytics (PS2)")
    st.markdown(
        """
        <div class="banner-box">
            <strong>PS2 Variables:</strong>
            Input: <code>marks (x), attendance (A)</code> →
            Derived: <code>μ, σ, z, r, b, R</code> →
            Parameters: <code>w, τ, A_min</code> →
            Output: <code>at-risk flag, precision &amp; recall</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Dataset & Controls")

        data_source = st.radio(
            "Dataset Source",
            ["Synthetic Dataset", "Upload Custom CSV"],
            help="Use the built-in synthetic generator or upload your own CSV matching the schema.",
        )

        uploaded_df: pd.DataFrame | None = None
        if data_source == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
            if uploaded_file is not None:
                try:
                    raw_csv = pd.read_csv(uploaded_file)
                    ok, msg, parsed_df = validate_uploaded_dataframe(raw_csv)
                    if ok:
                        st.success(msg)
                        uploaded_df = parsed_df
                    else:
                        st.error(msg)
                except Exception as e:
                    st.error(f"Could not read the CSV file: {e}")

        num_students = st.slider("Synthetic Cohort Size (Students)", 15, 60, 30, step=5)
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

        base_df = (
            uploaded_df
            if uploaded_df is not None
            else _cached_synthetic(int(num_students), int(seed))
        )

        st.divider()
        st.subheader("🚨 At-Risk Parameters (w, τ, A_min)")
        marks_cutoff = st.slider("τ — Score Threshold", 35, 75, 55)
        att_cutoff = st.slider("A_min — Min Attendance (%)", 50, 90, 75)
        slope_cutoff = st.slider("Declining Slope Cutoff (b)", -6.0, 0.0, -2.0, step=0.5)
        w_low_marks = st.slider("w — Low Marks Weight", 0.5, 3.0, 2.0, step=0.5)
        w_low_att = st.slider("w — Low Attendance Weight", 0.5, 3.0, 2.0, step=0.5)

        st.divider()
        st.subheader("🤖 AI Summary Engine")
        ai_provider = st.selectbox(
            "Summary Provider",
            ["Built-in Structured Engine", "Gemini API", "OpenAI API"],
        )
        api_key = ""
        if ai_provider != "Built-in Structured Engine":
            api_key = st.text_input(
                f"{ai_provider} Key",
                type="password",
                placeholder="Paste API key (optional — falls back cleanly)",
            )

        st.divider()
        st.subheader("🔍 Filter Subjects")
        all_subjects = sorted(base_df["subject"].unique().tolist())
        selected_subjects = st.multiselect("Subjects Included", all_subjects, default=all_subjects)

    if not selected_subjects:
        st.warning("Select at least one subject from the sidebar to display analytics.")
        return

    df = base_df[base_df["subject"].isin(selected_subjects)].copy()

    # ── Core Mathematical Computations ────────────────────────────────────────
    kpis = compute_cohort_kpis(df)
    subject_stats = compute_subject_stats(df)
    trend_table = compute_assessment_trend_table(df)
    corr_matrix = compute_subject_correlation_matrix(df)
    risk_df = compute_student_risk_table(
        df,
        marks_threshold=float(marks_cutoff),      # τ
        attendance_threshold=float(att_cutoff),   # A_min
        slope_threshold=float(slope_cutoff),
        w_low_marks=float(w_low_marks),           # w
        w_low_att=float(w_low_att),               # w
    )
    themes_df = extract_remark_keywords(df)

    high_risk_count = int((risk_df["risk_level"] == "High Risk").sum())
    mod_risk_count = int((risk_df["risk_level"] == "Moderate Risk").sum())

    # ── KPI Row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Students (n)", f"{kpis['total_students']}")
    c2.metric("μ (Mean Marks)", f"{kpis['mu']:.1f}", f"Pass {kpis['pass_rate_pct']:.1f}%")
    c3.metric("σ (Std Dev)", f"{kpis['sigma']:.1f}", f"σ² = {kpis['var_marks_sample']:.1f}")
    c4.metric("A̅ (Mean Attend.)", f"{kpis['mean_attendance']:.1f}%")
    c5.metric(
        "r (Corr Att.↔Marks)",
        f"{kpis['r']:.3f}",
        interpret_correlation(float(kpis["r"])),
    )
    c6.metric(
        "At-Risk (flag=1)",
        f"{high_risk_count}",
        f"+{mod_risk_count} moderate",
        delta_color="inverse",
    )

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📚 Subject-Wise & Correlation",
            "📈 Linear Trend Analysis",
            "📡 Attendance vs Performance",
            "🚨 At-Risk Indicators",
            "🤖 AI-Generated Summaries",
            "🧮 PS2 Variables & Math",
        ]
    )

    # ── Tab 1 ─────────────────────────────────────────────────────────────────
    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_subject_mean_variance(subject_stats), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_subject_distributions(df), use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(plot_attendance_vs_marks(df), use_container_width=True)
        with col_d:
            if len(selected_subjects) >= 2:
                st.plotly_chart(plot_subject_correlation_heatmap(corr_matrix), use_container_width=True)
            else:
                st.info("Select at least 2 subjects to compute a subject-to-subject correlation matrix.")

        st.subheader("Subject-Wise Mathematical Summary (μ, σ, r, b, R per subject)")
        st.dataframe(subject_stats, use_container_width=True, hide_index=True)

    # ── Tab 2 ─────────────────────────────────────────────────────────────────
    with tab2:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.plotly_chart(plot_cohort_linear_trend(trend_table), use_container_width=True)
        with col_t2:
            st.plotly_chart(plot_subject_trends(df), use_container_width=True)

        st.subheader("Cohort Assessment Breakdown & OLS Linear Trend (b, R)")
        st.dataframe(trend_table, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔎 Individual Student Linear Trend Inspector")
        student_names = sorted(df["student_name"].unique().tolist())
        chosen_student = st.selectbox("Choose a Student", student_names)
        stu_row = risk_df[risk_df["student_name"] == chosen_student].iloc[0]

        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("μ (Mean Marks)", f"{float(_get(stu_row, ('mean_marks', 'μ (mean_marks)'))):.1f}")
        sc2.metric("σ (Std Dev)", f"{float(_get(stu_row, ('std_marks', 'σ (std_marks)'))):.1f}")
        sc3.metric("z (z-score)", f"{float(_get(stu_row, ('z_score',))):.2f}")
        sc4.metric("b (Trend Slope)", f"{float(_get(stu_row, ('trend_slope', 'b (trend_slope)'))):+.2f}")
        sc5.metric("Risk", str(stu_row["risk_level"]))

        st.plotly_chart(plot_student_trajectory(df, chosen_student), use_container_width=True)

    # ── Tab 3 ─────────────────────────────────────────────────────────────────
    with tab3:
        st.subheader("📡 Attendance (A) vs Academic Performance — PS2 Correlation Analysis")
        st.markdown(
            """
            This panel shows how student attendance **A** relates to academic performance using all PS2
            derived variables: **r** (Pearson), **b** (OLS slope), **R²**, and **z** (z-score).
            """
        )
        st.plotly_chart(
            plot_attendance_performance_analysis(df, risk_df),
            use_container_width=True,
        )

        st.divider()
        st.subheader("Attendance vs Performance Summary Table (A, μ, σ, z, at-risk flag)")
        merge_cols = [c for c in ["student_id", "z_score", "at_risk_flag", "risk_level", "risk_flags"]
                      if c in risk_df.columns]
        att_perf_table = (
            df.groupby(["student_id", "student_name"], as_index=False)
            .agg(
                A=("attendance_pct", "mean"),
                mu=("marks", "mean"),
                sigma=("marks", "std"),
            )
            .merge(risk_df[merge_cols], on="student_id", how="left")
        )
        att_perf_table["A"] = att_perf_table["A"].round(1)
        att_perf_table["mu"] = att_perf_table["mu"].round(2)
        att_perf_table["sigma"] = att_perf_table["sigma"].round(2)
        att_perf_table = att_perf_table.rename(columns={
            "A": "A (attendance %)",
            "mu": "μ (mean marks)",
            "sigma": "σ (std dev)",
        })
        styled_att = _style_column(att_perf_table, _style_risk_level, ["risk_level"])
        st.dataframe(styled_att, use_container_width=True, hide_index=True)

    # ── Tab 4 ─────────────────────────────────────────────────────────────────
    with tab4:
        col_r1, col_r2 = st.columns([1.4, 1])
        with col_r1:
            st.plotly_chart(
                plot_risk_quadrant(risk_df, float(marks_cutoff), float(att_cutoff)),
                use_container_width=True,
            )
        with col_r2:
            st.plotly_chart(plot_risk_distribution(risk_df), use_container_width=True)

        st.subheader("Student At-Risk Register (PS2 output: at-risk flag, w·flags score)")
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ["High Risk", "Moderate Risk", "On Track"],
            default=["High Risk", "Moderate Risk", "On Track"],
        )
        labelled_risk = _label_risk_columns(risk_df)
        filtered_risk = labelled_risk[labelled_risk["risk_level"].isin(tier_filter)]

        display_cols = [c for c in RISK_DISPLAY_COLS if c in filtered_risk.columns]
        styled_risk = _style_column(filtered_risk[display_cols], _style_risk_level, ["risk_level"])
        st.dataframe(styled_risk, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📝 Instructor Remark Theme Frequency")
        st.dataframe(themes_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("⬇️ Export Full Report (Tables + Charts)")
        st.markdown(
            "Downloads a **ZIP** containing **9 analytics tables** (as properly labelled CSVs with PS2 "
            "variable names, including the Symbol→Code mapping and Variable Kind Bridge tables from the "
            "workshop slides) and 8–9 chart images (PNG, or interactive HTML if `kaleido` is not installed)."
        )
        if st.button("📦 Generate Export ZIP", type="primary"):
            with st.spinner("Building tables and rendering chart images…"):
                st.session_state["export_zip"] = _build_export_zip(
                    df=df,
                    kpis=kpis,
                    subject_stats=subject_stats,
                    trend_table=trend_table,
                    risk_df=risk_df,
                    corr_matrix=corr_matrix,
                    themes_df=themes_df,
                    marks_cutoff=float(marks_cutoff),
                    att_cutoff=float(att_cutoff),
                )
        # Kept in session_state so the button survives the rerun triggered by clicking download
        if "export_zip" in st.session_state:
            st.download_button(
                label="⬇️ Download student_performance_report.zip",
                data=st.session_state["export_zip"],
                file_name="student_performance_report.zip",
                mime="application/zip",
                use_container_width=True,
            )

    # ── Tab 5 ─────────────────────────────────────────────────────────────────
    with tab5:
        st.subheader("Cohort AI Performance Summary & Structured Insights")
        ai_result, warn_msg = generate_cohort_ai_summary(
            kpis=kpis,
            subject_stats=subject_stats,
            risk_df=risk_df,
            provider=ai_provider,
            api_key=api_key,
        )
        if warn_msg:
            st.info(warn_msg)

        st.caption(f"Generated via: **{ai_result.get('mode', ai_provider)}**")

        exec_summary = html.escape(str(ai_result.get("executive_summary", "")))
        st.markdown(
            f"""
            <div class="summary-card">
                <h4>📌 Executive Summary</h4>
                <p>{exec_summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_col, s_col = st.columns(2)
        with m_col:
            math_interp = ai_result.get("mathematical_interpretation", {})
            st.markdown("#### 📐 Mathematical Insights")
            st.write(f"**Mean & Variance:** {math_interp.get('mean_and_variance', '')}")
            st.write(f"**Attendance Correlation:** {math_interp.get('attendance_correlation', '')}")
            st.write(f"**Simple Linear Trend:** {math_interp.get('linear_trend', '')}")

        with s_col:
            subj_ins = ai_result.get("subject_insights", {})
            st.markdown("#### 📚 Subject Insights")
            st.write(f"**Top Performing:** {subj_ins.get('top_performing_subject', '')}")
            st.write(f"**Bottleneck Subject:** {subj_ins.get('bottleneck_subject', '')}")
            st.write(f"**Highest Variance:** {subj_ins.get('highest_variance_subject', '')}")

        traj = ai_result.get("notable_student_trajectories", {})
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("#### 🚀 Fastest Improving Students")
            for item in traj.get("fastest_improving", []):
                st.write(f"- {item}")
        with t_col2:
            st.markdown("#### 📉 Steepest Declining Students")
            for item in traj.get("steepest_decline", []):
                st.write(f"- {item}")

        st.markdown("#### ✅ Recommended Academic Interventions")
        for idx, rec in enumerate(ai_result.get("recommended_interventions", []), start=1):
            st.write(f"{idx}. {rec}")

        with st.expander("View Raw Structured JSON Output (LLM Pipeline Format)"):
            st.json(ai_result)

        st.divider()
        st.subheader("🎓 Per-Student AI Advisor Summary")
        target_student = st.selectbox(
            "Select Student for Individual AI Summary",
            risk_df["student_name"].tolist(),
            key="ai_student_select",
        )
        stu_summary_row = risk_df[risk_df["student_name"] == target_student].iloc[0]
        stu_records = df[df["student_name"] == target_student]
        narrative = generate_student_narrative(
            stu_summary_row, stu_records, provider=ai_provider, api_key=api_key
        )
        st.caption(f"Source: {narrative.get('source', '')}")
        st.info(narrative.get("summary", ""))
        st.write(f"**Strength:** {narrative.get('strengths', '')}")
        st.write(f"**Focus Area:** {narrative.get('focus_area', '')}")
        st.write("**Next Steps:**")
        for step in narrative.get("next_steps", []):
            st.write(f"- {step}")

    # ── Tab 6 ─────────────────────────────────────────────────────────────────
    with tab6:
        st.subheader("🧮 PS2 Variable Map & Mathematical Formulations (Live Values)")
        st.markdown(
            """
            | Category | Variable | Symbol | Live Value |
            |---|---|---|---|
            | Input | Mean marks (student scores) | x | raw data |
            | Input | Attendance | A | raw data |
            | Derived | Cohort Mean Marks | **μ** | **{mu}** |
            | Derived | Std Dev of Marks | **σ** | **{sigma}** |
            | Derived | z-score (per student vs cohort) | **z** | see Tab 2 |
            | Derived | Pearson Corr (A vs marks) | **r** | **{r}** |
            | Derived | OLS Slope | **b** | **{b:+.4f}** |
            | Derived | R² (Coefficient of Determination) | **R** | **{R:.4f}** |
            | Parameter | Score Threshold | **τ** | **{tau}** |
            | Parameter | Min Attendance | **A_min** | **{amin}%** |
            | Parameter | Risk Weights | **w** | **{w_m} / {w_a}** |
            | Output | At-Risk Flag | flag ∈ {{0,1}} | see Tab 4 |
            | Output | Precision & Recall | — | computed from flags |
            """.format(
                mu=kpis["mu"],
                sigma=kpis["sigma"],
                r=kpis["r"],
                b=float(kpis["b"]),
                R=float(kpis["R"]),
                tau=marks_cutoff,
                amin=att_cutoff,
                w_m=w_low_marks,
                w_a=w_low_att,
            )
        )

        st.divider()

        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**1. Mean — μ**")
            st.latex(r"\mu = \frac{1}{n} \sum_{i=1}^{n} x_i")
            st.write(f"→ μ = **{kpis['mu']}**  |  Mean Attendance Ā = **{kpis['mean_attendance']}%**")

            st.markdown("**2. Standard Deviation — σ**")
            st.latex(r"\sigma = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (x_i - \mu)^2}")
            st.write(f"→ σ = **{kpis['sigma']}**  |  σ² = **{kpis['var_marks_sample']}**")

            st.markdown("**3. z-score — z**")
            st.latex(r"z_i = \frac{x_i - \mu}{\sigma}")
            st.write("→ z < −1 ⟹ below-average student; z > +1 ⟹ above-average student (see Tab 3 histogram)")

        with f2:
            st.markdown("**4. Pearson Correlation — r**")
            st.latex(
                r"r = \frac{\sum_{i=1}^{n}(A_i - \bar{A})(x_i - \mu)}{\sqrt{\sum(A_i-\bar{A})^2 \cdot \sum(x_i-\mu)^2}}"
            )
            st.write(
                f"→ r = **{kpis['r']}**  ({interpret_correlation(float(kpis['r']))})"
                f"  —  Attendance vs Marks"
            )

            st.markdown("**5. OLS Linear Trend — b and R²**")
            st.latex(
                r"\hat{x} = b \cdot t + c, \quad b = \frac{\sum(t_i - \bar{t})(x_i - \mu)}{\sum(t_i - \bar{t})^2}"
            )
            st.latex(r"R^2 = 1 - \frac{SS_{res}}{SS_{tot}}")
            st.write(
                f"→ ŷ = **{float(kpis['b']):+.3f}** · t + {float(kpis['cohort_trend_intercept']):.2f}"
                f"  |  R² = **{float(kpis['R']):.4f}**"
            )

            st.markdown("**6. At-Risk Flag (output)**")
            st.latex(
                r"\text{flag}_i = \begin{cases} 1 & \text{if } w \cdot(\mu_i < \tau) + w \cdot(A_i < A_{min}) \geq \theta \\ 0 & \text{otherwise} \end{cases}"
            )
            st.write(
                f"→ τ = **{marks_cutoff}**, A_min = **{att_cutoff}%**, "
                f"w_marks = **{w_low_marks}**, w_att = **{w_low_att}**"
            )

        st.divider()
        st.subheader("📋 Active DataFrame (pandas) — marks & attendance")
        st.write(f"Shape: `{df.shape[0]} rows × {df.shape[1]} columns`")
        st.dataframe(df, use_container_width=True, height=380)


if __name__ == "__main__":
    main()
