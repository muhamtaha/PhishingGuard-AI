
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

    grouped = (
        df.groupby(FEATURE_COLUMNS)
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

    conflicts = grouped[
        grouped["unique_labels"] > 1
    ].copy()

    conflicts = conflicts.sort_values(
        "total_records",
        ascending=False
    )

    print("\nTotal conflicting combinations:", len(conflicts))

    print("\nAll conflicting feature combinations:\n")

    for index, row in conflicts.iterrows():

        print("=" * 60)

        print("Conflict:", index)

        print(
            "Total records:",
            row["total_records"]
        )

        print(
            "Phishing:",
            row["phishing_records"]
        )

        print(
            "Legitimate:",
            row["legitimate_records"]
        )

        print("\nFeature values:")

        for feature in FEATURE_COLUMNS:
            print(
                f"{feature}: {row[feature]}"
            )

    output_file = (
        PROJECT_ROOT
        / "machine-learning"
        / "datasets"
        / "conflicting_feature_combinations.csv"
    )

    conflicts.to_csv(
        output_file,
        index=False
    )

    print("\nReport saved:")
    print(output_file)


if __name__ == "__main__":
    main()
