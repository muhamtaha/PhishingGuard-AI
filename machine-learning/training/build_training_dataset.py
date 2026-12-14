
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features


INPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset_v2.csv"
)

REJECTED_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "rejected_records_audit.csv"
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
    print("Loading cleaned dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["URL", "ClassLabel"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    print("Original records:", len(df))

    records = []
    rejected_records = []

    print("\nExtracting URL features...")

    for index, row in df.iterrows():

        try:
            url = row["URL"]
            label = int(row["ClassLabel"])

            if label not in (0, 1):
                raise ValueError("Invalid class label.")

            features = extract_url_features(url)

            if list(features.keys()) != FEATURE_COLUMNS:
                raise ValueError(
                    "Unexpected feature structure."
                )

            record = {
                **features,
                "ClassLabel": label,
            }

            records.append(record)

        except (ValueError, TypeError) as error:

            rejected_records.append({
                "row_index": index,
                "URL": row["URL"],
                "ClassLabel": row["ClassLabel"],
                "rejection_reason": str(error),
            })

        if (index + 1) % 10000 == 0:
            print(
                f"Processed {index + 1} records..."
            )

    result = pd.DataFrame(
        records,
        columns=FEATURE_COLUMNS + ["ClassLabel"],
    )

    audit = pd.DataFrame(
        rejected_records,
        columns=[
            "row_index",
            "URL",
            "ClassLabel",
            "rejection_reason",
        ],
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    audit.to_csv(
        REJECTED_FILE,
        index=False,
    )

    print("\nDataset generation completed.")

    print("Accepted records:", len(result))
    print("Rejected records:", len(rejected_records))
    print("Dataset shape:", result.shape)

    print("\nClass distribution:")

    if not result.empty:
        print(
            result["ClassLabel"]
            .value_counts()
            .sort_index()
        )
    else:
        print("No accepted records.")

    print("\nFeature columns:")
    print(result.columns.tolist())

    print("\nSaved training dataset:")
    print(OUTPUT_FILE)

    print("\nSaved rejection audit:")
    print(REJECTED_FILE)


if __name__ == "__main__":
    main()
