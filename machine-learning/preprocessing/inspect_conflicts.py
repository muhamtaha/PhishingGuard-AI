

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset.csv"
)


def main():
    df = pd.read_csv(DATASET)

    features = [
        column for column in df.columns
        if column != "ClassLabel"
    ]

    conflicts = (
        df.groupby(features)["ClassLabel"]
        .agg(["size", "nunique"])
        .reset_index()
    )

    conflicts = conflicts[conflicts["nunique"] > 1]

    conflicts = conflicts.sort_values(
        "size", ascending=False
    )

    print("TOP 5 CONFLICTING FEATURE COMBINATIONS:")

    print(conflicts.head(5).to_string(index=False))

    print("\nLABEL COUNTS FOR LARGEST CONFLICT:")

    largest = conflicts.iloc[0]

    mask = (df[features] == largest[features].values).all(axis=1)

    print(df.loc[mask, "ClassLabel"].value_counts().to_string())


if __name__ == "__main__":
    main()
