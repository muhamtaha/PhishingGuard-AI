

from pathlib import Path

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset.csv"
)


def main():
    print("Loading training dataset...")

    df = pd.read_csv(DATASET_FILE)

    X = df.drop(columns=["ClassLabel"])
    y = df["ClassLabel"]

    groups = pd.util.hash_pandas_object(X, index=False)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    _, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    test_df = df.iloc[test_indices].copy()

    print("\nHTTPS DISTRIBUTION BY CLASS:")

    print(
        pd.crosstab(
            test_df["ClassLabel"],
            test_df["uses_https"],
            margins=True,
        )
    )

    print("\nHTTPS PERCENTAGE WITHIN EACH CLASS:")

    print(
        (
            pd.crosstab(
                test_df["ClassLabel"],
                test_df["uses_https"],
                normalize="index",
            ) * 100
        ).round(2)
    )

    print("\nHTTPS-ONLY BASELINE:")

    # HTTP (0) predicts phishing (0).
    # HTTPS (1) predicts legitimate (1).
    predictions = test_df["uses_https"].astype(int)

    print(
        "Accuracy:",
        accuracy_score(test_df["ClassLabel"], predictions)
    )

    print(
        "Phishing precision:",
        precision_score(
            test_df["ClassLabel"],
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print(
        "Phishing recall:",
        recall_score(
            test_df["ClassLabel"],
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print(
        "Phishing F1:",
        f1_score(
            test_df["ClassLabel"],
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX:")

    print(
        confusion_matrix(
            test_df["ClassLabel"],
            predictions,
            labels=[0, 1],
        )
    )


if __name__ == "__main__":
    main()
