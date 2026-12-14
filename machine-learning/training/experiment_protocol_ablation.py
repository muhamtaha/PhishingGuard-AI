
from pathlib import Path
import sys
import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "machine-learning" / "datasets"
MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"

DATASET_FILE = DATASET_DIR / "training_dataset_features_v2.csv"
SPLIT_FILE = DATASET_DIR / "domain_split_report.csv"

OUTPUT_DIR = DATASET_DIR / "protocol_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

PROTOCOL_FEATURES = [
    "scheme_missing",
    "scheme_http",
    "scheme_https",
]

EXPERIMENTS = {
    "baseline_21_features": FEATURE_COLUMNS,
    "ablation_18_features": [
        feature for feature in FEATURE_COLUMNS
        if feature not in PROTOCOL_FEATURES
    ],
}


def calculate_metrics(model, X_test, y_test, features):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    phishing_index = list(model.classes_).index(0)
    phishing_scores = probabilities[:, phishing_index]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    phishing_precision = precision_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    phishing_recall = recall_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    phishing_f1 = f1_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    false_positive_rate = (
        matrix[1, 0] / matrix[1].sum()
        if matrix[1].sum() else 0
    )

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_scores,
    )

    return {
        "features": len(features),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "phishing_precision": float(phishing_precision),
        "phishing_recall": float(phishing_recall),
        "phishing_f1": float(phishing_f1),
        "false_positive_rate": float(false_positive_rate),
        "roc_auc_phishing": float(auc),
        "confusion_matrix": matrix.tolist(),
    }


def main():
    print("Loading original V2 dataset and split...")

    df = pd.read_csv(DATASET_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    required_split_columns = {"source_row_index", "split"}
    if not required_split_columns.issubset(split_df.columns):
        raise ValueError("Split report is missing required columns.")

    if df["source_row_index"].duplicated().any():
        raise ValueError("Duplicate source_row_index in dataset.")

    if split_df["source_row_index"].duplicated().any():
        raise ValueError("Duplicate source_row_index in split report.")

    merged = df.merge(
        split_df[["source_row_index", "split"]],
        on="source_row_index",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError("Some records have no original split assignment.")

    merged = merged.drop(columns=["_merge"])

    if merged["split"].isnull().any():
        raise ValueError("Missing split assignments.")

    if not set(merged["split"].unique()).issubset({"train", "test"}):
        raise ValueError("Unexpected split value.")

    train_df = merged[merged["split"] == "train"].copy()
    test_df = merged[merged["split"] == "test"].copy()

    train_groups = set(train_df["group_identifier"])
    test_groups = set(test_df["group_identifier"])
    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            f"Group leakage detected: {len(overlap)} overlapping groups."
        )

    if set(train_df["ClassLabel"].unique()) != {0, 1}:
        raise ValueError("Training set must contain both classes.")

    if set(test_df["ClassLabel"].unique()) != {0, 1}:
        raise ValueError("Test set must contain both classes.")

    print("\nOriginal split verified.")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Group overlap:", len(overlap))

    results = {}

    for experiment_name, features in EXPERIMENTS.items():
        print("\n" + "=" * 55)
        print("EXPERIMENT:", experiment_name)
        print("Number of features:", len(features))
        print("=" * 55)

        X_train = train_df[features]
        y_train = train_df["ClassLabel"]

        X_test = test_df[features]
        y_test = test_df["ClassLabel"]

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )

        print("Training...")
        model.fit(X_train, y_train)

        print("Evaluating...")
        metrics = calculate_metrics(
            model,
            X_test,
            y_test,
            features,
        )

        results[experiment_name] = metrics

        model_path = OUTPUT_DIR / f"{experiment_name}.joblib"
        joblib.dump(model, model_path)

        print(json.dumps(metrics, indent=4))
        print("Saved model:", model_path)

    results_path = OUTPUT_DIR / "comparison_metrics.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    comparison = pd.DataFrame(results).T
    comparison.to_csv(OUTPUT_DIR / "comparison_metrics.csv")

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)
    print(comparison.to_string())

    print("\nResults saved in:", OUTPUT_DIR)
    print("Original production model was not modified.")


if __name__ == "__main__":
    main()
