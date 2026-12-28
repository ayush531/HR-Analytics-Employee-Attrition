"""
HR Analytics – Employee Attrition Analysis Using Python
Author: Ayush Trivedi

Purpose
-------
A reusable exploratory data analysis (EDA) script for an HR dataset.
It summarizes workforce data and explores attrition by department,
job role, overtime, age band, gender, and job satisfaction.

Before running
--------------
1. Install dependencies:
   pip install pandas numpy matplotlib seaborn openpyxl
2. Put your HR dataset in the project folder.
3. Update DATA_PATH below to the correct CSV or Excel filename.
4. If your dataset uses different column names, update COLUMN_MAP.

This script does not assume or claim any business findings. It calculates
them from the dataset you provide.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# --------------------------- CONFIGURATION ---------------------------

DATA_PATH = Path("HR_Analytics.csv")  # Example: Path("WA_Fn-UseC_-HR-Employee-Attrition.csv")
OUTPUT_DIR = Path("hr_analytics_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Map standard project names to the exact names in your dataset.
# Edit the values on the right if your CSV/Excel uses different headers.
COLUMN_MAP = {
    "attrition": "Attrition",
    "department": "Department",
    "job_role": "JobRole",
    "overtime": "OverTime",
    "age_band": "AgeBand",
    "gender": "Gender",
    "job_satisfaction": "JobSatisfaction",
}

sns.set_theme(style="whitegrid")


# ------------------------------ HELPERS ------------------------------

def load_data(file_path: Path) -> pd.DataFrame:
    """Load CSV or Excel data based on the file extension."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path.resolve()}\n"
            "Update DATA_PATH at the top of this script."
        )

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError("Supported formats are .csv, .xlsx, and .xls")


def resolve_columns(df: pd.DataFrame) -> dict:
    """Return available standard-to-actual column mappings."""
    resolved = {}
    for standard_name, actual_name in COLUMN_MAP.items():
        if actual_name in df.columns:
            resolved[standard_name] = actual_name
        else:
            print(f"Column not found: {actual_name!r} (used for {standard_name})")
    return resolved


def save_plot(filename: str) -> None:
    """Save the current Matplotlib figure and close it."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def attrition_rate(series: pd.Series) -> float:
    """Calculate attrition percentage for Yes/No-style attrition values."""
    values = series.dropna().astype(str).str.strip().str.lower()
    if values.empty:
        return np.nan
    yes_count = values.isin(["yes", "y", "true", "1", "left"]).sum()
    return 100 * yes_count / len(values)


# ------------------------------ ANALYSIS ------------------------------

def main() -> None:
    df = load_data(DATA_PATH)
    print("\n========== DATA OVERVIEW ==========")
    print("Shape:", df.shape)
    print("\nFirst five rows:\n", df.head())
    print("\nColumn names:\n", df.columns.tolist())

    print("\n========== DATA QUALITY ==========")
    quality = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
        "data_type": df.dtypes.astype(str),
    })
    print(quality)
    quality.to_csv(OUTPUT_DIR / "data_quality_summary.csv")

    duplicate_count = int(df.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count}")
    print("\nDescriptive statistics:\n", df.describe(include="all").T)

    cols = resolve_columns(df)
    if "attrition" not in cols:
        print(
            "\nAttrition column is unavailable. Update COLUMN_MAP['attrition'] "
            "to match your dataset header. General data-quality outputs were saved."
        )
        return

    attrition_col = cols["attrition"]
    print("\n========== ATTRITION SUMMARY ==========")
    print(df[attrition_col].value_counts(dropna=False))
    overall_rate = attrition_rate(df[attrition_col])
    print(f"\nOverall attrition rate: {overall_rate:.2f}%")

    # Overall attrition distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=attrition_col, order=df[attrition_col].value_counts().index)
    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition")
    plt.ylabel("Number of Employees")
    save_plot("01_attrition_distribution.png")

    # Attrition by the selected workforce dimensions
    dimensions = [
        ("department", "Department"),
        ("job_role", "Job Role"),
        ("overtime", "Overtime"),
        ("age_band", "Age Band"),
        ("gender", "Gender"),
        ("job_satisfaction", "Job Satisfaction"),
    ]

    summary_tables = []
    for key, display_name in dimensions:
        if key not in cols:
            continue

        group_col = cols[key]
        temp = df[[group_col, attrition_col]].dropna().copy()
        temp["_is_attrition"] = (
            temp[attrition_col].astype(str).str.strip().str.lower()
            .isin(["yes", "y", "true", "1", "left"])
        )

        grouped = temp.groupby(group_col, dropna=False).agg(
            employee_count=(attrition_col, "size"),
            attrition_count=("_is_attrition", "sum"),
            attrition_rate_percent=("_is_attrition", "mean"),
        ).reset_index()
        grouped["attrition_rate_percent"] = (
            grouped["attrition_rate_percent"] * 100
        ).round(2)
        grouped.insert(0, "dimension", display_name)
        summary_tables.append(grouped)

        print(f"\n--- Attrition by {display_name} ---")
        print(grouped.to_string(index=False))

        # Plot attrition rate by group
        plt.figure(figsize=(9, 5))
        plot_data = grouped.sort_values("attrition_rate_percent", ascending=False)
        sns.barplot(
            data=plot_data,
            x=group_col,
            y="attrition_rate_percent",
        )
        plt.title(f"Attrition Rate by {display_name}")
        plt.xlabel(display_name)
        plt.ylabel("Attrition Rate (%)")
        plt.xticks(rotation=30, ha="right")
        save_plot(f"attrition_by_{key}.png")

    if summary_tables:
        combined = pd.concat(summary_tables, ignore_index=True, sort=False)
        combined.to_csv(OUTPUT_DIR / "attrition_by_workforce_factors.csv", index=False)

    # Numeric correlation heatmap (descriptive, not causal)
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(10, 7))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap – Numeric HR Variables")
        save_plot("correlation_heatmap.png")

    print("\nAnalysis complete.")
    print(f"Tables and charts saved in: {OUTPUT_DIR.resolve()}")
    print(
        "\nInterpretation reminder: group differences and correlations are "
        "descriptive associations; they do not by themselves establish causation."
    )


if __name__ == "__main__":
    main()
