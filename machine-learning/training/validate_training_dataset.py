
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
    print("Loading training dataset...")

    df = pd.read_csv(DATASET_FILE)

    print("\nDataset shape:")
    print(df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nClass distribution:")
    print(df["ClassLabel"].value_counts().sort_index())

    print("\nFeature data types:")
    print(df.dtypes)

    print("\nFeature ranges:")
    print(df[FEATURE_COLUMNS].describe().T)

    binary_features = [
        "uses_https",
        "has_ip_address",
        "has_suspicious_keyword",
    ]

    print("\nBinary feature validation:")

    for feature in binary_features:
        values = sorted(df[feature].dropna().unique())
        print(f"{feature}: {values}")

        if not set(values).issubset({0, 1}):
            print("WARNING: Unexpected binary values!")

    print("\nLabel validation:")

    labels = sorted(df["ClassLabel"].dropna().unique())
    print(labels)

    if not set(labels).issubset({0, 1}):
        print("WARNING: Unexpected class labels!")

    print("\nValidation inspection completed.")


if __name__ == "__main__":
    main()
