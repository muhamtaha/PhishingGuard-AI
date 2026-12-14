
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "url_features_extracted1.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)


def main():
    print("Loading dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Original shape:", df.shape)

    # Remove records without a target label.
    df = df.dropna(subset=["ClassLabel"]).copy()

    # Validate target labels.
    df = df[df["ClassLabel"].isin([0, 1])].copy()
    df["ClassLabel"] = df["ClassLabel"].astype(int)

    # Normalize URLs for duplicate checking.
    df["URL"] = df["URL"].astype(str).str.strip()

    # Remove exact duplicate records.
    df = df.drop_duplicates()

    # Check for URLs with conflicting labels.
    conflicting_urls = (
        df.groupby("URL")["ClassLabel"]
        .nunique()
    )

    conflicting_urls = conflicting_urls[
        conflicting_urls > 1
    ]

    print("Conflicting URLs:", len(conflicting_urls))

    # Remove URLs with conflicting labels.
    df = df[
        ~df["URL"].isin(conflicting_urls.index)
    ].copy()

    df = df.reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCleaning completed.")
    print("Cleaned shape:", df.shape)
    print("\nClass distribution:")
    print(df["ClassLabel"].value_counts().sort_index())
    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
