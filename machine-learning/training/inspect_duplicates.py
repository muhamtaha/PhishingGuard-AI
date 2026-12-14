
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset_v2.csv"
)

FEATURE_COLUMNS = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_subdomains",
    "num_hyphens",
    "num_at_symbols",
    "num_digits",
    "num_special_chars",
    "query_parameter_count",
    "uses_https",
    "has_ip_address",
    "has_suspicious_keyword",
]

def main():
    print("Loading dataset...")

    df = pd.read_csv(DATASET_FILE)

    # Count unique feature combinations.
    grouped = (
        df.groupby(FEATURE_COLUMNS, dropna=False)
        .agg(
            total_records=("ClassLabel", "size"),
            unique_labels=("ClassLabel", "nunique"),
            phishing_records=(
                "ClassLabel",
                lambda x: (x == 0).sum()
            ),
            legitimate_records=(
                "ClassLabel",
                lambda x: (x == 1).sum()
            ),
        )
        .reset_index()
    )

    print("\nTotal records:", len(df))
    print("Unique feature combinations:", len(grouped))

    print(
        "Repeated feature combinations:",
        (grouped["total_records"] > 1).sum()
    )

    # Find feature combinations with conflicting labels.
    conflicts = grouped[
        grouped["unique_labels"] > 1
    ].copy()

    print(
        "\nConflicting feature combinations:",
        len(conflicts)
    )

    print(
        "Records in conflicting combinations:",
        conflicts["total_records"].sum()
    )

    print("\nLargest repeated combinations:")

    largest = grouped.sort_values(
        "total_records",
        ascending=False
    ).head(10)

    print(
        largest[
            [
                "total_records",
                "unique_labels",
                "phishing_records",
                "legitimate_records",
            ]
        ].to_string(index=False)
    )

    # Save reports without modifying the original dataset.
    output_dir = (
        PROJECT_ROOT
        / "machine-learning"
        / "datasets"
    )

    grouped.to_csv(
        output_dir / "feature_combination_report.csv",
        index=False
    )

    conflicts.to_csv(
        output_dir / "conflicting_feature_combinations.csv",
        index=False
    )

    print("\nReports saved successfully.")

if __name__ == "__main__":
    main()
