

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_collision_analysis.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_pattern_report.csv"
)


def main():

    print("=" * 60)
    print("PHISHINGGUARD AI - DOMAIN PATTERN ANALYSIS")
    print("=" * 60)

    # Check input file
    if not INPUT_PATH.exists():
        print("\nERROR: Input file not found:")
        print(INPUT_PATH)
        return

    # Load dataset
    print("\nLoading collision records...")
    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "domain_without_www",
        "ClassLabel"
    ]

    # Validate columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("\nERROR: Missing columns:", missing_columns)
        return

    # Clean domain values
    domains = (
        df["domain_without_www"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    # Extract domain patterns
    df["domain_length"] = domains.str.len()

    df["hyphen_count"] = (
        domains.str.count("-")
    )

    df["digit_count"] = (
        domains.str.count(r"\d")
    )

    df["letter_count"] = (
        domains.str.count(r"[a-z]")
    )

    # Feature columns
    feature_columns = [
        "domain_length",
        "hyphen_count",
        "digit_count",
        "letter_count"
    ]

    # Basic dataset information
    print("\nDATASET INFORMATION")
    print("-" * 40)

    print("Total records:", len(df))
    print("Unique domains:", domains.nunique())

    print("\nLabel distribution:")
    print(
        df["ClassLabel"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Statistics by label
    print("\nFEATURE STATISTICS BY LABEL")
    print("-" * 40)

    statistics = (
        df.groupby("ClassLabel")[feature_columns]
        .agg(["mean", "min", "max", "std"])
        .round(2)
    )

    print(statistics.to_string())

    # Individual phishing-labelled records
    print("\nPHISHING-LABELLED DOMAINS")
    print("-" * 40)

    phishing_records = df[
        df["ClassLabel"] == 0
    ]

    if phishing_records.empty:
        print("No phishing-labelled records found.")
    else:
        print(
            phishing_records[
                ["domain_without_www"] + feature_columns
            ].to_string(index=False)
        )

    # Individual legitimate-labelled records
    print("\nLEGITIMATE-LABELLED DOMAIN EXAMPLES")
    print("-" * 40)

    legitimate_records = df[
        df["ClassLabel"] == 1
    ]

    if legitimate_records.empty:
        print("No legitimate-labelled records found.")
    else:
        print(
            legitimate_records[
                ["domain_without_www"] + feature_columns
            ].head(10).to_string(index=False)
        )

    # Unique feature combinations by label
    print("\nUNIQUE DOMAIN PATTERN COMBINATIONS")
    print("-" * 40)

    pattern_counts = (
        df.groupby(
            ["ClassLabel"] + feature_columns
        )
        .size()
        .reset_index(name="record_count")
        .sort_values(
            ["ClassLabel", "record_count"],
            ascending=[True, False]
        )
    )

    print(pattern_counts.to_string(index=False))

    # Check whether domain patterns differ by label
    print("\nPATTERN COMPARISON")
    print("-" * 40)

    for column in feature_columns:

        phishing_values = set(
            phishing_records[column].unique()
        )

        legitimate_values = set(
            legitimate_records[column].unique()
        )

        common_values = (
            phishing_values & legitimate_values
        )

        print(f"\n{column}:")
        print("Phishing unique values:", sorted(phishing_values))
        print("Legitimate unique values:", sorted(legitimate_values))
        print("Common values:", sorted(common_values))

    # Save complete analysis
    df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nReport saved at:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
