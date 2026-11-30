"""AI-generated structured performance summaries (LLM API + offline fallback)."""

from __future__ import annotations

import json
import os
from typing import Any
import pandas as pd
import requests

from src.analytics import interpret_correlation


def _build_prompt_payload(
    kpis: dict[str, Any],
    subject_stats: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> dict[str, Any]:
    """Assemble compact statistical metrics for structured LLM summarization."""
    high_risk = risk_df[risk_df["risk_level"] == "High Risk"].head(5)
    moderate_risk = risk_df[risk_df["risk_level"] == "Moderate Risk"].head(5)

    return {
        "cohort_kpis": kpis,
        "subjects": subject_stats[
            ["subject", "mean_marks", "variance_marks", "std_marks", "att_marks_corr", "trend_slope", "pass_rate_pct"]
        ].to_dict(orient="records"),
        "risk_counts": risk_df["risk_level"].value_counts().to_dict(),
        "top_high_risk_students": high_risk[
            ["student_id", "student_name", "mean_marks", "mean_attendance", "trend_slope", "risk_flags", "weakest_subject"]
        ].to_dict(orient="records"),
        "sample_moderate_risk_students": moderate_risk[
            ["student_id", "student_name", "mean_marks", "mean_attendance", "trend_slope", "risk_flags"]
        ].to_dict(orient="records"),
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response string."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _generate_offline_structured_summary(
    kpis: dict[str, Any],
    subject_stats: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> dict[str, Any]:
    """Deterministic structured insights when no external LLM API key is provided."""
    best_subj = subject_stats.iloc[0]
    weakest_subj = subject_stats.iloc[-1]
    highest_var_subj = subject_stats.sort_values("variance_marks", ascending=False).iloc[0]

    corr = float(kpis["attendance_marks_corr"])
    corr_label = interpret_correlation(corr)
    slope = float(kpis["cohort_trend_slope"])

    if slope > 1.0:
        trend_desc = f"upward (+{slope:.2f} marks per assessment), showing steady cohort improvement"
    elif slope < -1.0:
        trend_desc = f"downward ({slope:.2f} marks per assessment), signaling growing academic fatigue or difficulty"
    else:
        trend_desc = f"flat ({slope:+.2f} marks per assessment), indicating stable overall cohort scoring"

    high_risk_df = risk_df[risk_df["risk_level"] == "High Risk"]
    mod_risk_df = risk_df[risk_df["risk_level"] == "Moderate Risk"]
    on_track_df = risk_df[risk_df["risk_level"] == "On Track"]

    improving_students = risk_df.sort_values("trend_slope", ascending=False).head(3)
    declining_students = risk_df.sort_values("trend_slope", ascending=True).head(3)

    interventions: list[str] = []
    if len(high_risk_df) > 0:
        names = ", ".join(high_risk_df["student_name"].head(4).tolist())
        interventions.append(
            f"Immediate 1-on-1 academic mentoring and attendance recovery plan for {len(high_risk_df)} High-Risk student(s), led by: {names}."
        )
    if float(weakest_subj["mean_marks"]) < 65:
        interventions.append(
            f"Schedule targeted remedial workshops in {weakest_subj['subject']} (lowest mean: {weakest_subj['mean_marks']:.1f}, pass rate: {weakest_subj['pass_rate_pct']:.1f}%)."
        )
    interventions.append(
        f"Standardize practice sets in {highest_var_subj['subject']} to reduce score inequality (highest variance: {highest_var_subj['variance_marks']:.1f}, std: {highest_var_subj['std_marks']:.1f})."
    )
    if corr >= 0.35:
        interventions.append(
            f"Enforce early 75% attendance alerts: attendance shows a {corr_label.lower()} link to marks (r = {corr:.2f})."
        )

    return {
        "mode": "Built-in Structured Analytics Engine (Offline)",
        "executive_summary": (
            f"Across {kpis['total_students']} students ({kpis['total_records']} assessment records), "
            f"the cohort achieved a mean score of {kpis['mean_marks']:.1f}/100 (sample variance s^2 = {kpis['var_marks_sample']:.1f}, "
            f"std = {kpis['std_marks']:.1f}) with an average attendance of {kpis['mean_attendance']:.1f}%. "
            f"Overall performance is {trend_desc}. "
            f"Currently, {len(high_risk_df)} student(s) are High Risk, {len(mod_risk_df)} are Moderate Risk, "
            f"and {len(on_track_df)} are On Track."
        ),
        "mathematical_interpretation": {
            "mean_and_variance": (
                f"Cohort mean is {kpis['mean_marks']:.2f} with variance s^2 = {kpis['var_marks_sample']:.2f} "
                f"(spread +/- {kpis['std_marks']:.2f} pts). {highest_var_subj['subject']} has the widest dispersion "
                f"(s^2 = {highest_var_subj['variance_marks']:.2f})."
            ),
            "attendance_correlation": (
                f"Pearson r = {corr:.3f} ({corr_label}) between attendance percentage and marks."
            ),
            "linear_trend": (
                f"OLS trendline y = {kpis['cohort_trend_slope']:+.2f}*x + {kpis['cohort_trend_intercept']:.2f} "
                f"(R^2 = {kpis['cohort_trend_r2']:.3f}) across sequential assessments."
            ),
        },
        "subject_insights": {
            "top_performing_subject": f"{best_subj['subject']} (Mean: {best_subj['mean_marks']:.1f}, Pass Rate: {best_subj['pass_rate_pct']:.1f}%)",
            "bottleneck_subject": f"{weakest_subj['subject']} (Mean: {weakest_subj['mean_marks']:.1f}, Pass Rate: {weakest_subj['pass_rate_pct']:.1f}%)",
            "highest_variance_subject": f"{highest_var_subj['subject']} (Variance: {highest_var_subj['variance_marks']:.1f})",
        },
        "notable_student_trajectories": {
            "fastest_improving": [
                f"{r['student_name']} ({r['trend_slope']:+.2f} pts/exam, Mean {r['mean_marks']:.1f})"
                for _, r in improving_students.iterrows()
            ],
            "steepest_decline": [
                f"{r['student_name']} ({r['trend_slope']:+.2f} pts/exam, Mean {r['mean_marks']:.1f})"
                for _, r in declining_students.iterrows()
            ],
        },
        "recommended_interventions": interventions,
    }


def _call_gemini_api(api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Call Gemini REST API to produce structured JSON insights."""
    prompt = (
        "You are an academic data analyst. Analyze the following student performance statistics "
        "(mean, variance, Pearson correlation, OLS linear trend, and at-risk flags) and return ONLY valid JSON "
        "with these exact top-level keys:\n"
        "- executive_summary (string, 3-4 sentences citing actual numbers)\n"
        "- mathematical_interpretation (object with keys: mean_and_variance, attendance_correlation, linear_trend)\n"
        "- subject_insights (object with keys: top_performing_subject, bottleneck_subject, highest_variance_subject)\n"
        "- notable_student_trajectories (object with keys: fastest_improving [list of strings], steepest_decline [list of strings])\n"
        "- recommended_interventions (list of 3-5 actionable strings)\n\n"
        f"DATA:\n{json.dumps(payload, indent=2)}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
    }
    resp = requests.post(url, json=body, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = _extract_json_object(text)
    parsed["mode"] = "Gemini API (gemini-2.5-flash)"
    return parsed


def _call_openai_api(api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Call OpenAI Chat Completions API to produce structured JSON insights."""
    prompt = (
        "You are an academic data analyst. Analyze these student performance metrics and return ONLY valid JSON "
        "with keys: executive_summary, mathematical_interpretation (mean_and_variance, attendance_correlation, linear_trend), "
        "subject_insights (top_performing_subject, bottleneck_subject, highest_variance_subject), "
        "notable_student_trajectories (fastest_improving, steepest_decline), and recommended_interventions.\n\n"
        f"DATA:\n{json.dumps(payload, indent=2)}"
    )
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "gpt-4o-mini",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        },
        timeout=25,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    parsed = _extract_json_object(text)
    parsed["mode"] = "OpenAI API (gpt-4o-mini)"
    return parsed


def generate_cohort_ai_summary(
    kpis: dict[str, Any],
    subject_stats: pd.DataFrame,
    risk_df: pd.DataFrame,
    provider: str = "Built-in Structured Engine",
    api_key: str = "",
) -> tuple[dict[str, Any], str | None]:
    """Generate structured cohort insights using an LLM API or built-in engine.

    Returns (summary_dict, warning_message_or_none).
    """
    payload = _build_prompt_payload(kpis, subject_stats, risk_df)

    effective_key = api_key.strip()
    if provider == "Gemini API":
        effective_key = effective_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not effective_key:
            return _generate_offline_structured_summary(kpis, subject_stats, risk_df), (
                "No Gemini API key provided — showing Built-in Structured Engine output."
            )
        try:
            return _call_gemini_api(effective_key, payload), None
        except Exception as exc:
            return _generate_offline_structured_summary(kpis, subject_stats, risk_df), (
                f"Gemini API call failed ({exc}); fell back to Built-in Structured Engine."
            )

    if provider == "OpenAI API":
        effective_key = effective_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not effective_key:
            return _generate_offline_structured_summary(kpis, subject_stats, risk_df), (
                "No OpenAI API key provided — showing Built-in Structured Engine output."
            )
        try:
            return _call_openai_api(effective_key, payload), None
        except Exception as exc:
            return _generate_offline_structured_summary(kpis, subject_stats, risk_df), (
                f"OpenAI API call failed ({exc}); fell back to Built-in Structured Engine."
            )

    return _generate_offline_structured_summary(kpis, subject_stats, risk_df), None


def generate_student_narrative(
    student_row: pd.Series,
    student_df: pd.DataFrame,
    provider: str = "Built-in Structured Engine",
    api_key: str = "",
) -> dict[str, Any]:
    """Generate a personalized structured summary for an individual student."""
    subj_means = student_df.groupby("subject")["marks"].mean().round(1).to_dict()
    name = str(student_row["student_name"])
    mean_m = float(student_row["mean_marks"])
    std_m = float(student_row["std_marks"])
    att = float(student_row["mean_attendance"])
    slope = float(student_row["trend_slope"])
    risk = str(student_row["risk_level"])

    if provider == "Gemini API" and (api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()):
        key = api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
        try:
            prompt = (
                "Write a concise JSON object with keys 'summary' (2-3 sentences), 'strengths', 'focus_area', "
                "and 'next_steps' (list of 2 concrete actions) for this student:\n"
                + json.dumps(
                    {
                        "student_name": name,
                        "mean_marks": mean_m,
                        "std_dev": std_m,
                        "mean_attendance": att,
                        "trend_slope_per_exam": slope,
                        "risk_level": risk,
                        "risk_flags": student_row["risk_flags"],
                        "subject_averages": subj_means,
                    }
                )
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
                },
                timeout=20,
            )
            resp.raise_for_status()
            parsed = _extract_json_object(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
            parsed["source"] = "Gemini API"
            return parsed
        except Exception:
            pass

    trend_phrase = (
        f"an encouraging upward trend ({slope:+.2f} marks/exam)"
        if slope > 1.0
        else (
            f"a concerning downward trend ({slope:+.2f} marks/exam)"
            if slope < -1.0
            else f"a steady trajectory ({slope:+.2f} marks/exam)"
        )
    )
    consistency = "consistent" if std_m < 10 else "moderately variable" if std_m < 14 else "highly inconsistent"

    actions = []
    if att < 75:
        actions.append(f"Raise attendance from {att:.1f}% above the 75% minimum threshold.")
    if slope < -1.5:
        actions.append("Review recent assessments with the instructor to reverse the score drop.")
    actions.append(f"Prioritize targeted practice in {student_row['weakest_subject']}.")
    if len(actions) < 2:
        actions.append(f"Maintain momentum in {student_row['strongest_subject']} and attempt stretch problems.")

    return {
        "source": "Built-in Structured Engine",
        "summary": (
            f"{name} is currently classified as {risk} with a mean score of {mean_m:.1f}/100 "
            f"(std dev {std_m:.1f}, {consistency}) and {att:.1f}% attendance. "
            f"Across assessments, {name} shows {trend_phrase}."
        ),
        "strengths": f"Strongest performance in {student_row['strongest_subject']} ({subj_means.get(student_row['strongest_subject'], mean_m):.1f} avg).",
        "focus_area": f"Needs support in {student_row['weakest_subject']} ({subj_means.get(student_row['weakest_subject'], mean_m):.1f} avg).",
        "next_steps": actions[:3],
    }
