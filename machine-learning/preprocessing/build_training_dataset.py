
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    / "training_dataset.csv"
)


def main():
    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_FILE)

    records = []
    rejected = 0

    print("Recalculating URL features...")

    for _, row in df.iterrows():
        try:
            features = extract_url_features(row["URL"])

            features["ClassLabel"] = int(row["ClassLabel"])

            records.append(features)

        except (ValueError, TypeError):
            rejected += 1

    training_df = pd.DataFrame(records)

    training_df.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset preparation completed.")
    print("Original records:", len(df))
    print("Accepted records:", len(training_df))
    print("Rejected records:", rejected)

    print("\nClass distribution:")
    print(training_df["ClassLabel"].value_counts().sort_index())

    print("\nFinal columns:")
    print(training_df.columns.tolist())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
