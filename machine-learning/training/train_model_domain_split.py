
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "grouped_training_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"

MODEL_FILE = (
    MODEL_DIR / "random_forest_domain_split.joblib"
)

SPLIT_REPORT = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_report.csv"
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
    print("=" * 60)
    print("PHISHINGGUARD AI - DOMAIN/IP SPLIT TRAINING")
    print("=" * 60)

    if not DATASET_FILE.exists():
        raise FileNotFoundError(DATASET_FILE)

    df = pd.read_csv(DATASET_FILE)

    required_columns = (
        FEATURE_COLUMNS
        + ["ClassLabel", "group_identifier"]
    )

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values detected.")

    X = df[FEATURE_COLUMNS]
    y = df["ClassLabel"]
    groups = df["group_identifier"]

    print("\nDATASET")
    print("-" * 60)
    print("Records:", len(df))
    print("Features:", len(FEATURE_COLUMNS))
    print("Unique groups:", groups.nunique())

    print("\nOriginal label distribution:")
    print(y.value_counts().sort_index())

    print("\nCreating group-aware split...")

    splitter = GroupShuffleSplit(
        n_splits=20,
        test_size=0.20,
        random_state=42,
    )

    best_split = None
    best_score = float("inf")

    for train_idx, test_idx in splitter.split(
        X, y, groups=groups
    ):
        y_train_candidate = y.iloc[train_idx]
        y_test_candidate = y.iloc[test_idx]

        if (
            y_train_candidate.nunique() < 2
            or y_test_candidate.nunique() < 2
        ):
            continue

        test_fraction = len(test_idx) / len(df)

        train_phishing_fraction = (
            y_train_candidate.eq(0).mean()
        )

        test_phishing_fraction = (
            y_test_candidate.eq(0).mean()
        )

        score = (
            abs(test_fraction - 0.20)
            + abs(
                train_phishing_fraction
                - test_phishing_fraction
            )
        )

        if score < best_score:
            best_score = score
            best_split = (train_idx, test_idx)

    if best_split is None:
        raise RuntimeError(
            "Could not find a valid split containing both classes."
        )

    train_indices, test_indices = best_split

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\nSPLIT VERIFICATION")
    print("-" * 60)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Group overlap:", len(overlap))

    if overlap:
        raise RuntimeError(
            "Group leakage detected. Training stopped."
        )

    print("\nTraining label distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting label distribution:")
    print(y_test.value_counts().sort_index())

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("\nMODEL EVALUATION")
    print("-" * 60)

    predictions = model.predict(X_test)

    print(
        "Accuracy:",
        accuracy_score(y_test, predictions)
    )

    print(
        "Phishing precision:",
        precision_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print(
        "Phishing recall:",
        recall_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print(
        "Phishing F1:",
        f1_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    print("\nConfusion Matrix [0=Phishing, 1=Legitimate]:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0,
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    split_report = df[
        ["source_row_index", "URL", "group_identifier",
         "identifier_type", "ClassLabel"]
    ].copy()

    split_report["split"] = "train"
    split_report.loc[test_indices, "split"] = "test"

    split_report.to_csv(SPLIT_REPORT, index=False)

    print("\nSAVED FILES")
    print("-" * 60)
    print("Experimental model:", MODEL_FILE)
    print("Split report:", SPLIT_REPORT)

    print("\nTRAINING COMPLETED")
    print("Group overlap verified: ZERO")


if __name__ == "__main__":
    main()
