
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "models"
    / "random_forest_domain_split.joblib"
)

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "grouped_training_dataset.csv"
)

REPORT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_report.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_feature_importance.csv"
)

ERROR_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_errors.csv"
)


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("PHISHINGGUARD AI - MODEL ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. CHECK FILES
    # --------------------------------------------------------

    required_files = [
        MODEL_FILE,
        DATASET_FILE,
        REPORT_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # --------------------------------------------------------
    # 2. LOAD FILES
    # --------------------------------------------------------

    print("\nLoading model and datasets...")

    model = joblib.load(MODEL_FILE)

    dataset = pd.read_csv(DATASET_FILE)

    split = pd.read_csv(REPORT_FILE)

    print("Model loaded.")
    print("Dataset records:", len(dataset))
    print("Split report records:", len(split))

    # --------------------------------------------------------
    # 3. GET MODEL FEATURES
    # --------------------------------------------------------

    feature_columns = list(model.feature_names_in_)

    print("\nModel features:", len(feature_columns))

    missing_features = [
        column
        for column in feature_columns
        if column not in dataset.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # --------------------------------------------------------
    # 4. SELECT TEST RECORDS
    # --------------------------------------------------------

    print("\nSelecting test records...")

    test_split = split[
        split["split"] == "test"
    ].copy()

    if test_split.empty:
        raise ValueError("No test records found.")

    print("Test records in split report:", len(test_split))

    # --------------------------------------------------------
    # 5. RECOVER ORIGINAL DATASET RECORDS
    # --------------------------------------------------------

    test = test_split.merge(
        dataset,
        on="source_row_index",
        how="left",
        validate="one_to_one",
        suffixes=("_report", "_dataset"),
    )

    if len(test) != len(test_split):
        raise ValueError(
            "Some test records could not be matched."
        )

    # Check required columns after merge.
    required_after_merge = (
        feature_columns
        + [
            "URL_dataset",
            "group_identifier_dataset",
            "ClassLabel_dataset",
        ]
    )

    missing_after_merge = [
        column
        for column in required_after_merge
        if column not in test.columns
    ]

    if missing_after_merge:
        raise ValueError(
            f"Missing columns after merge: {missing_after_merge}"
        )

    if test[feature_columns].isnull().any().any():
        raise ValueError(
            "Missing feature values detected in test data."
        )

    if test["ClassLabel_dataset"].isnull().any():
        raise ValueError(
            "Missing actual labels detected."
        )

    # --------------------------------------------------------
    # 6. MODEL PREDICTIONS
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    X_test = test[feature_columns]

    y_test = test["ClassLabel_dataset"].astype(int)

    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # 7. FEATURE IMPORTANCE
    # --------------------------------------------------------

    print("\nFEATURE IMPORTANCE")
    print("-" * 60)

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        by="importance",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        importance.to_string(index=False)
    )

    print(
        "\nTotal importance:",
        importance["importance"].sum()
    )

    # --------------------------------------------------------
    # 8. ERROR ANALYSIS
    # --------------------------------------------------------

    print("\nERROR ANALYSIS")
    print("-" * 60)

    errors = test.copy()

    errors["actual_label"] = y_test.to_numpy()

    errors["predicted_label"] = predictions

    errors = errors[
        errors["actual_label"]
        != errors["predicted_label"]
    ].copy()

    errors["actual_class"] = errors[
        "actual_label"
    ].map({
        0: "Phishing",
        1: "Legitimate",
    })

    errors["predicted_class"] = errors[
        "predicted_label"
    ].map({
        0: "Phishing",
        1: "Legitimate",
    })

    print("Total test records:", len(test))

    print(
        "Incorrect predictions:",
        len(errors)
    )

    print("\nError types:")

    if errors.empty:
        print("No incorrect predictions.")
    else:
        print(
            errors[
                ["actual_class", "predicted_class"]
            ].value_counts()
        )

    # --------------------------------------------------------
    # 9. DISPLAY SAMPLE INCORRECT PREDICTIONS
    # --------------------------------------------------------

    print("\nSAMPLE INCORRECT PREDICTIONS")
    print("-" * 60)

    if not errors.empty:

        display_columns = [
            "URL_dataset",
            "group_identifier_dataset",
            "actual_class",
            "predicted_class",
        ]

        sample_errors = errors[
            display_columns
        ].head(15).rename(
            columns={
                "URL_dataset": "URL",
                "group_identifier_dataset": "group_identifier",
            }
        )

        print(
            sample_errors.to_string(index=False)
        )

    else:
        print("No errors to display.")

    # --------------------------------------------------------
    # 10. SAVE ERROR REPORT
    # --------------------------------------------------------

    errors.to_csv(
        ERROR_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 11. COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nSaved files:")

    print("Feature importance:")
    print(OUTPUT_FILE)

    print("\nPrediction errors:")
    print(ERROR_FILE)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
