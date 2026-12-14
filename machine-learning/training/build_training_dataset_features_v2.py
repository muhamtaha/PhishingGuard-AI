
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features_v2 import (
    extract_url_features_v2
)


DATASET_DIR = PROJECT_ROOT / "machine-learning" / "datasets"

INPUT_FILE = DATASET_DIR / "grouped_training_dataset.csv"

SPLIT_FILE = DATASET_DIR / "domain_split_report.csv"

OUTPUT_FILE = (
    DATASET_DIR / "training_dataset_features_v2.csv"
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
    "has_ip_address",
    "has_suspicious_keyword",
    "scheme_missing",
    "scheme_http",
    "scheme_https",
    "path_segment_count",
    "path_token_count",
    "has_download_extension",
    "has_executable_extension",
    "has_download_keyword",
]

METADATA_COLUMNS = [
    "source_row_index",
    "URL",
    "group_identifier",
    "identifier_type",
    "ClassLabel",
]


def main():

    print("Loading V1 grouped dataset...")

    df = pd.read_csv(INPUT_FILE)

    split_df = pd.read_csv(SPLIT_FILE)

    required_columns = set(METADATA_COLUMNS)

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Grouped dataset is missing required columns."
        )

    if not required_columns.issubset(split_df.columns):
        raise ValueError(
            "Split report is missing required columns."
        )

    if df["source_row_index"].duplicated().any():
        raise ValueError(
            "Duplicate source row indexes found."
        )

    if split_df["source_row_index"].duplicated().any():
        raise ValueError(
            "Duplicate source row indexes in split report."
        )

    print("Extracting V2 features...")

    records = []

    for position, row in df.iterrows():

        try:
            features = extract_url_features_v2(row["URL"])

        except ValueError as error:
            raise ValueError(
                f"Feature extraction failed at source row "
                f"{row['source_row_index']}: {error}"
            ) from error

        if len(features) != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Unexpected feature count at source row "
                f"{row['source_row_index']}."
            )

        record = {
            column: row[column]
            for column in METADATA_COLUMNS
        }

        record.update(features)

        records.append(record)

        if (position + 1) % 10000 == 0:
            print(f"Processed {position + 1} records")

    v2_df = pd.DataFrame(records)

    # Verify exact feature structure.
    if list(v2_df[FEATURE_COLUMNS].columns) != FEATURE_COLUMNS:
        raise ValueError("V2 feature columns do not match.")

    # Verify the original records are preserved.
    if len(v2_df) != len(df):
        raise ValueError("Record count changed.")

    comparison = v2_df[
        METADATA_COLUMNS
    ].merge(
        split_df[METADATA_COLUMNS],
        on="source_row_index",
        how="outer",
        suffixes=("_v2", "_split"),
        indicator=True,
        validate="one_to_one",
    )

    if not (comparison["_merge"] == "both").all():
        raise ValueError(
            "V2 dataset and split report contain different records."
        )

    for column in [
        "URL",
        "group_identifier",
        "identifier_type",
        "ClassLabel",
    ]:

        if not (
            comparison[f"{column}_v2"]
            == comparison[f"{column}_split"]
        ).all():

            raise ValueError(
                f"Mismatch found in column: {column}"
            )

    # Check missing values and feature types.
    if v2_df[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError("Missing feature values found.")

    if not all(
        pd.api.types.is_integer_dtype(v2_df[column])
        for column in FEATURE_COLUMNS
    ):
        raise ValueError("Non-integer feature detected.")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    v2_df.to_csv(OUTPUT_FILE, index=False)

    print("\nV2 DATASET CREATED SUCCESSFULLY")
    print("=" * 45)

    print("Total records:", len(v2_df))
    print("Total features:", len(FEATURE_COLUMNS))
    print("Unique groups:", v2_df["group_identifier"].nunique())

    print("\nClass distribution:")
    print(v2_df["ClassLabel"].value_counts().sort_index())

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
