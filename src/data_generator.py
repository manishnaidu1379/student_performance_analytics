"""Synthetic dataset generator and CSV validator for Student Performance Analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

SUBJECTS = [
    "Mathematics",
    "Python Programming",
    "Data Structures",
    "Applied Physics",
    "Communication Skills",
]

ASSESSMENTS = [
    ("Assessment 1 (Quiz)", 1),
    ("Assessment 2 (Midterm)", 2),
    ("Assessment 3 (Lab)", 3),
    ("Assessment 4 (Final)", 4),
]

FIRST_NAMES = [
    "Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Sneha", "Karthik", "Meera",
    "Arjun", "Priya", "Siddharth", "Kavya", "Nikhil", "Ishita", "Aditya",
    "Riya", "Pranav", "Neha", "Varun", "Pooja", "Rahul", "Tanvi", "Harsh",
    "Shreya", "Kiran", "Divya", "Manish", "Nandini", "Suresh", "Aishwarya",
    "Dev", "Swati", "Gaurav", "Lakshmi", "Yash", "Bhavna", "Om", "Kritika",
    "Tarun", "Sakshi",
]

LAST_NAMES = [
    "Sharma", "Verma", "Reddy", "Nair", "Patel", "Iyer", "Gupta", "Rao",
    "Kulkarni", "Joshi", "Mehta", "Singh", "Das", "Menon", "Choudhary",
]

REQUIRED_COLUMNS = {
    "student_id",
    "student_name",
    "subject",
    "assessment",
    "assessment_order",
    "marks",
    "attendance_pct",
}


def _generate_remark(marks: float, attendance: float, archetype: str) -> str:
    """Create realistic qualitative remarks for optional text-processing tasks."""
    if archetype == "high_performer":
        return "Consistent participation; strong conceptual clarity and timely lab submissions."
    if archetype == "improving":
        return "Showed steady improvement across assessments after regular doubt-clearing sessions."
    if archetype == "declining":
        return "Started well but recent scores dropped; needs check-in on workload and attendance."
    if archetype == "at_risk":
        return "Low attendance impacting topic continuity; recommended for remedial mentoring."
    if marks < 50:
        return "Struggled with problem-solving speed; extra practice worksheets advised."
    if attendance < 75:
        return "Irregular attendance observed; missed key practical demonstrations."
    return "Moderate performance with uneven scores across topics; steady revision needed."


def generate_synthetic_dataset(num_students: int = 30, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic student marks and attendance DataFrame.

    Each student has records across 5 subjects and 4 sequential assessments,
    incorporating distinct academic archetypes (high performers, improving,
    declining, erratic, and at-risk) so mean, variance, correlation, and
    linear trends produce meaningful insights.
    """
    rng = np.random.default_rng(seed)

    # Archetype probabilities ensure realistic cohort mix
    archetypes = ["high_performer", "steady", "improving", "declining", "erratic", "at_risk"]
    weights = [0.22, 0.30, 0.14, 0.12, 0.10, 0.12]

    rows: list[dict[str, object]] = []
    used_names: set[str] = set()

    for idx in range(1, num_students + 1):
        student_id = f"STU{idx:03d}"

        # Ensure unique readable names
        for _ in range(50):
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        else:
            name = f"Student {idx:03d}"

        archetype = str(rng.choice(archetypes, p=weights))

        # Baseline parameters per archetype
        if archetype == "high_performer":
            base_mark = rng.uniform(80, 91)
            base_attendance = rng.uniform(88, 98)
            trend_slope = rng.uniform(0.5, 2.2)
            noise_std = rng.uniform(3.0, 5.5)
        elif archetype == "steady":
            base_mark = rng.uniform(65, 78)
            base_attendance = rng.uniform(78, 91)
            trend_slope = rng.uniform(-0.8, 1.2)
            noise_std = rng.uniform(4.5, 7.5)
        elif archetype == "improving":
            base_mark = rng.uniform(50, 62)
            base_attendance = rng.uniform(76, 89)
            trend_slope = rng.uniform(4.5, 7.5)
            noise_std = rng.uniform(4.0, 6.5)
        elif archetype == "declining":
            base_mark = rng.uniform(72, 82)
            base_attendance = rng.uniform(66, 80)
            trend_slope = rng.uniform(-7.0, -3.5)
            noise_std = rng.uniform(4.5, 7.0)
        elif archetype == "erratic":
            base_mark = rng.uniform(55, 72)
            base_attendance = rng.uniform(70, 86)
            trend_slope = rng.uniform(-1.5, 1.5)
            noise_std = rng.uniform(13.0, 18.0)
        else:  # at_risk
            base_mark = rng.uniform(34, 49)
            base_attendance = rng.uniform(50, 69)
            trend_slope = rng.uniform(-2.5, 0.8)
            noise_std = rng.uniform(5.0, 9.0)

        # Subject difficulty offsets so subject-wise charts have clear patterns
        subject_offsets = {
            "Mathematics": -4.0,
            "Python Programming": 3.5,
            "Data Structures": -2.5,
            "Applied Physics": -3.0,
            "Communication Skills": 6.0,
        }

        for subject in SUBJECTS:
            subj_affinity = rng.normal(0.0, 4.0)
            for assessment_name, order in ASSESSMENTS:
                # Attendance evolves slightly with trend
                att_drift = (order - 1) * (trend_slope * 0.45)
                attendance = float(
                    np.clip(base_attendance + att_drift + rng.normal(0, 3.2), 35.0, 100.0)
                )

                # Marks depend on baseline, subject difficulty, linear trend, and attendance effect
                attendance_bonus = (attendance - 78.0) * 0.18
                expected_mark = (
                    base_mark
                    + subject_offsets[subject]
                    + subj_affinity
                    + (order - 1) * trend_slope
                    + attendance_bonus
                )
                marks = float(np.clip(expected_mark + rng.normal(0, noise_std), 12.0, 100.0))

                rows.append(
                    {
                        "student_id": student_id,
                        "student_name": name,
                        "subject": subject,
                        "assessment": assessment_name,
                        "assessment_order": order,
                        "marks": round(marks, 1),
                        "attendance_pct": round(attendance, 1),
                        "remarks": _generate_remark(marks, attendance, archetype),
                    }
                )

    df = pd.DataFrame(rows)
    return df


def validate_uploaded_dataframe(df: pd.DataFrame) -> tuple[bool, str, pd.DataFrame]:
    """Validate and normalize an uploaded CSV DataFrame."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return (
            False,
            f"Missing required columns: {', '.join(sorted(missing))}",
            df,
        )

    for col in ("assessment_order", "marks", "attendance_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["assessment_order", "marks", "attendance_pct"]].isna().any().any():
        return (
            False,
            "Columns 'assessment_order', 'marks', and 'attendance_pct' must contain valid numbers.",
            df,
        )

    if "remarks" not in df.columns:
        df["remarks"] = "No instructor remarks provided."

    df["marks"] = df["marks"].clip(0, 100)
    df["attendance_pct"] = df["attendance_pct"].clip(0, 100)
    return True, "Dataset validated successfully.", df
