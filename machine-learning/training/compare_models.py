
from pathlib import Path
import sys

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "machine-learning" / "datasets"
MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"

V1_MODEL = MODEL_DIR / "random_forest_domain_split.joblib"
V2_MODEL = MODEL_DIR / "random_forest_features_v2.joblib"

V1_DATASET = DATASET_DIR / "grouped_training_dataset.csv"
V2_DATASET = DATASET_DIR / "training_dataset_features_v2.csv"

SPLIT_FILE = DATASET_DIR / "domain_split_report.csv"

OUTPUT_FILE = DATASET_DIR / "v1_v2_comparison.csv"

V1_FEATURES = [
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

V2_FEATURES = [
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


def evaluate_model(model, dataset, split_df, features, model_name):

    merged = dataset.merge(
        split_df[["source_row_index", "split"]],
        on="source_row_index",
        how="left",
        validate="one_to_one",
    )

    if merged["split"].isnull().any():
        raise ValueError(
            f"{model_name}: Missing split assignments."
        )

    test_df = merged[merged["split"] == "test"].copy()

    X_test = test_df[features]
    y_test = test_df["ClassLabel"]

    # Verify feature names and ordering when available.
    model_features = list(model.feature_names_in_)

    if model_features != features:
        raise ValueError(
            f"{model_name}: Model feature order does not match."
        )

    predictions = model.predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    # Label 0 = phishing.
    metrics = {
        "model": model_name,
        "test_records": len(test_df),
        "features": len(features),
        "accuracy": accuracy_score(y_test, predictions),
        "phishing_precision": precision_score(
            y_test, predictions, pos_label=0, zero_division=0
        ),
        "phishing_recall": recall_score(
            y_test, predictions, pos_label=0, zero_division=0
        ),
        "phishing_f1": f1_score(
            y_test, predictions, pos_label=0, zero_division=0
        ),
        "missed_phishing": int(matrix[0][1]),
        "false_alarms": int(matrix[1][0]),
        "total_errors": int((y_test != predictions).sum()),
    }

    print(f"\n{model_name} CONFUSION MATRIX")
    print("Labels: [0 = Phishing, 1 = Legitimate]")
    print(matrix)

    return metrics


def main():

    print("Loading models...")

    if not all(path.exists() for path in [
        V1_MODEL, V2_MODEL, V1_DATASET, V2_DATASET, SPLIT_FILE
    ]):
        raise FileNotFoundError(
            "One or more required model or dataset files are missing."
        )

    v1_model = joblib.load(V1_MODEL)
    v2_model = joblib.load(V2_MODEL)

    print("Both models loaded successfully.")

    v1_df = pd.read_csv(V1_DATASET)
    v2_df = pd.read_csv(V2_DATASET)
    split_df = pd.read_csv(SPLIT_FILE)

    # Verify that both datasets contain the same records and labels.
    v1_check = v1_df[
        ["source_row_index", "URL", "ClassLabel", "group_identifier"]
    ].sort_values("source_row_index").reset_index(drop=True)

    v2_check = v2_df[
        ["source_row_index", "URL", "ClassLabel", "group_identifier"]
    ].sort_values("source_row_index").reset_index(drop=True)

    pd.testing.assert_frame_equal(v1_check, v2_check)

    print("Dataset record identity verified.")

    # Evaluate both models on the same original test split.
    v1_metrics = evaluate_model(
        v1_model,
        v1_df,
        split_df,
        V1_FEATURES,
        "V1",
    )

    v2_metrics = evaluate_model(
        v2_model,
        v2_df,
        split_df,
        V2_FEATURES,
        "V2",
    )

    results = pd.DataFrame([
        v1_metrics,
        v2_metrics,
    ])

    print("\nV1 VS V2 COMPARISON")
    print("=" * 65)

    print(results.to_string(index=False))

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nComparison saved successfully:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
