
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
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "machine-learning" / "datasets"
MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"

DATASET_FILE = DATASET_DIR / "training_dataset_features_v2.csv"
SPLIT_FILE = DATASET_DIR / "domain_split_report.csv"

MODEL_FILE = MODEL_DIR / "random_forest_features_v2.joblib"
METRICS_FILE = DATASET_DIR / "features_v2_metrics.json"
IMPORTANCE_FILE = DATASET_DIR / "features_v2_importance.csv"
PREDICTIONS_FILE = DATASET_DIR / "features_v2_test_predictions.csv"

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

    print("Loading V2 dataset and original split...")

    df = pd.read_csv(DATASET_FILE)
    split_df = pd.read_csv(SPLIT_FILE)

    if not set(FEATURE_COLUMNS + METADATA_COLUMNS).issubset(df.columns):
        raise ValueError("V2 dataset is missing required columns.")

    if not {"source_row_index", "split"}.issubset(split_df.columns):
        raise ValueError("Split report is missing required columns.")

    if df["source_row_index"].duplicated().any():
        raise ValueError("Duplicate source row indexes in V2 dataset.")

    if split_df["source_row_index"].duplicated().any():
        raise ValueError("Duplicate source row indexes in split report.")

    # Attach the original V1 train/test assignment.
    merged = df.merge(
        split_df[["source_row_index", "split"]],
        on="source_row_index",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError("Some V2 records have no original split assignment.")

    merged = merged.drop(columns=["_merge"])

    if merged["split"].isnull().any():
        raise ValueError("Missing train/test assignments.")

    if not set(merged["split"].unique()).issubset({"train", "test"}):
        raise ValueError("Unexpected split name found.")

    train_df = merged[merged["split"] == "train"].copy()
    test_df = merged[merged["split"] == "test"].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["ClassLabel"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["ClassLabel"]

    # Confirm no domain/IP group appears in both sets.
    train_groups = set(train_df["group_identifier"])
    test_groups = set(test_df["group_identifier"])

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            f"Group leakage detected: {len(overlap)} overlapping groups."
        )

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training set must contain both labels.")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Test set must contain both labels.")

    print("\nOriginal split verified.")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Group overlap:", len(overlap))
    print("Features:", len(FEATURE_COLUMNS))

    print("\nTraining V2 Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nEvaluating V2 model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    # Label 0 represents phishing.
    phishing_precision = precision_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    phishing_recall = recall_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    phishing_f1 = f1_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\nV2 RESULTS")
    print("=" * 45)

    print(f"Accuracy:           {accuracy:.6f}")
    print(f"Phishing precision: {phishing_precision:.6f}")
    print(f"Phishing recall:    {phishing_recall:.6f}")
    print(f"Phishing F1:        {phishing_f1:.6f}")

    print("\nConfusion Matrix")
    print("Labels: [0 = Phishing, 1 = Legitimate]")
    print(matrix)

    print("\nClassification Report")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0,
        )
    )

    # Save the V2 model separately.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    # Save metrics.
    metrics = {
        "model": "Random Forest V2",
        "features": len(FEATURE_COLUMNS),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "training_groups": len(train_groups),
        "testing_groups": len(test_groups),
        "group_overlap": len(overlap),
        "accuracy": float(accuracy),
        "phishing_precision": float(phishing_precision),
        "phishing_recall": float(phishing_recall),
        "phishing_f1": float(phishing_f1),
        "confusion_matrix": matrix.tolist(),
        "labels": {
            "0": "Phishing",
            "1": "Legitimate",
        },
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save feature importance.
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values(
        by="importance",
        ascending=False,
    )

    importance_df.to_csv(IMPORTANCE_FILE, index=False)

    # Save individual test predictions.
    predictions_df = test_df[
        METADATA_COLUMNS + ["split"]
    ].copy()

    predictions_df["predicted_label"] = predictions

    predictions_df["prediction_correct"] = (
        predictions_df["ClassLabel"]
        == predictions_df["predicted_label"]
    )

    predictions_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    print("\nFILES SAVED")
    print("=" * 45)
    print("Model:", MODEL_FILE)
    print("Metrics:", METRICS_FILE)
    print("Feature importance:", IMPORTANCE_FILE)
    print("Test predictions:", PREDICTIONS_FILE)

    print("\nV2 TRAINING AND EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
