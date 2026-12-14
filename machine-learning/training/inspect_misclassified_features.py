
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ERROR_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_errors.csv"
)

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "grouped_training_dataset.csv"
)

DETAILS_OUTPUT = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "error_feature_details.csv"
)

SUMMARY_OUTPUT = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "error_group_summary.csv"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PHISHINGGUARD AI - MISCLASSIFICATION INVESTIGATION")
    print("=" * 65)

    # Load data
    errors = pd.read_csv(ERROR_FILE)
    dataset = pd.read_csv(DATASET_FILE)

    print("\nTotal incorrect predictions:", len(errors))

    # Feature columns
    feature_columns = [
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

    # Validate columns
    required_error_columns = [
        "URL_dataset",
        "group_identifier_dataset",
        "actual_class",
        "predicted_class",
    ] + feature_columns

    missing = [
        col for col in required_error_columns
        if col not in errors.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in error report: {missing}"
        )

    # ========================================================
    # 1. FEATURE DETAILS
    # ========================================================

    print("\nFEATURE VALUES OF INCORRECT PREDICTIONS")
    print("-" * 65)

    details_columns = [
        "URL_dataset",
        "group_identifier_dataset",
        "actual_class",
        "predicted_class",
    ] + feature_columns

    details = errors[details_columns].copy()

    details.to_csv(
        DETAILS_OUTPUT,
        index=False,
    )

    print(
        details.to_string(index=False)
    )

    # ========================================================
    # 2. DOMAIN-LEVEL ERROR SUMMARY
    # ========================================================

    print("\nDOMAIN-LEVEL ERROR SUMMARY")
    print("-" * 65)

    summary = (
        errors
        .groupby(
            [
                "group_identifier_dataset",
                "actual_class",
                "predicted_class",
            ]
        )
        .size()
        .reset_index(name="error_count")
        .sort_values(
            by="error_count",
            ascending=False,
        )
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    print(
        summary.to_string(index=False)
    )

    # ========================================================
    # 3. LABEL DISTRIBUTION FOR ERROR DOMAINS
    # ========================================================

    print("\nFULL DATASET LABEL DISTRIBUTION")
    print("-" * 65)

    error_groups = errors[
        "group_identifier_dataset"
    ].dropna().unique()

    group_data = dataset[
        dataset["group_identifier"].isin(error_groups)
    ]

    distribution = (
        group_data
        .groupby(
            ["group_identifier", "ClassLabel"]
        )
        .size()
        .unstack(
            fill_value=0
        )
    )

    distribution = distribution.rename(
        columns={
            0: "phishing_records",
            1: "legitimate_records",
        }
    )

    distribution["total_records"] = (
        distribution.sum(axis=1)
    )

    print(
        distribution
        .sort_values(
            by="total_records",
            ascending=False,
        )
        .to_string()
    )

    # ========================================================
    # 4. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 65)
    print("INVESTIGATION FILES CREATED")
    print("=" * 65)

    print("\nFeature details:")
    print(DETAILS_OUTPUT)

    print("\nDomain error summary:")
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
