
import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from backend.app.services.url_features_v2 import (
    extract_url_features_v2
)


DATASET = (
    ROOT
    / "machine-learning"
    / "datasets"
    / "external_evaluation_phiusiil"
    / "phiusiil_domain_disjoint_predictions.csv"
)

MODEL_DIR = (
    ROOT
    / "machine-learning"
    / "datasets"
    / "protocol_ablation"
)

OUTPUT_DIR = MODEL_DIR / "external_results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MODELS = {
    "baseline_21_features":
        MODEL_DIR / "baseline_21_features.joblib",

    "ablation_18_features":
        MODEL_DIR / "ablation_18_features.joblib",
}


# ============================================================
# 2. VERIFY FILES
# ============================================================

def check_files():

    print("\nChecking required files...")

    required_files = [
        DATASET,
        *MODELS.values()
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

        print(f"FOUND: {path.name}")

    print("\nAll required files found.")


# ============================================================
# 3. LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading external diagnostic dataset...")

    df = pd.read_csv(DATASET)

    required_columns = {
        "URL",
        "label"
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            f"Dataset is missing columns: {missing}"
        )

    df = df.dropna(
        subset=["URL", "label"]
    ).copy()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise"
    ).astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):

        raise ValueError(
            "Expected labels: 0=phishing, 1=legitimate."
        )

    print(f"Evaluation rows: {len(df)}")

    print("\nGround-truth distribution:")

    print(
        df["label"]
        .value_counts()
        .sort_index()
        .rename(
            index={
                0: "Phishing",
                1: "Legitimate"
            }
        )
    )

    return df


# ============================================================
# 4. EXTRACT URL FEATURES
# ============================================================

def extract_features(df):

    print("\nExtracting URL features...")

    feature_rows = []

    for index, url in enumerate(df["URL"]):

        features = extract_url_features_v2(
            str(url)
        )

        feature_rows.append(features)

        if (index + 1) % 10000 == 0:

            print(
                f"Processed {index + 1}/{len(df)} URLs"
            )

    X = pd.DataFrame(feature_rows)

    print("\nFeature extraction completed.")

    print(
        f"Feature matrix shape: {X.shape}"
    )

    return X


# ============================================================
# 5. EVALUATE MODEL
# ============================================================

def evaluate_model(
    model_name,
    model_path,
    X,
    y_true
):

    print("\n" + "=" * 65)

    print(f"MODEL: {model_name}")

    print("=" * 65)

    model = joblib.load(model_path)

    expected_features = list(
        model.feature_names_in_
    )

    missing_features = (
        set(expected_features) - set(X.columns)
    )

    if missing_features:

        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_model = X[expected_features]

    predictions = model.predict(X_model)

    probabilities = model.predict_proba(
        X_model
    )

    classes = list(model.classes_)

    phishing_index = classes.index(0)

    phishing_scores = probabilities[
        :,
        phishing_index
    ]

    # --------------------------------------------------------
    # Correct confusion matrix interpretation
    #
    # Labels: [0, 1]
    # 0 = Phishing
    # 1 = Legitimate
    #
    # Matrix:
    # [[TP, FN],
    #  [FP, TN]]
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tp, fn, fp, tn = cm.ravel()

    # --------------------------------------------------------
    # Protocol-specific phishing evaluation
    # --------------------------------------------------------

    phishing_mask = (
        y_true == 0
    )

    https_mask = (
        X["scheme_https"].to_numpy() == 1
    )

    http_mask = (
        X["scheme_http"].to_numpy() == 1
    )

    https_phishing = (
        phishing_mask & https_mask
    )

    http_phishing = (
        phishing_mask & http_mask
    )

    https_total = int(
        https_phishing.sum()
    )

    http_total = int(
        http_phishing.sum()
    )

    https_detected = int(
        np.sum(
            predictions[https_phishing] == 0
        )
    )

    http_detected = int(
        np.sum(
            predictions[http_phishing] == 0
        )
    )

    https_missed = (
        https_total - https_detected
    )

    http_missed = (
        http_total - http_detected
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    metrics = {

        "model": model_name,

        "features": len(expected_features),

        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "phishing_precision": precision_score(
            y_true,
            predictions,
            pos_label=0,
            zero_division=0
        ),

        "phishing_recall": recall_score(
            y_true,
            predictions,
            pos_label=0,
            zero_division=0
        ),

        "phishing_f1": f1_score(
            y_true,
            predictions,
            pos_label=0,
            zero_division=0
        ),

        "roc_auc_phishing": roc_auc_score(
            (y_true == 0).astype(int),
            phishing_scores
        ),

        "true_phishing_detected": int(tp),

        "missed_phishing": int(fn),

        "legitimate_false_positives": int(fp),

        "true_legitimate": int(tn),

        "https_phishing_total": https_total,

        "https_phishing_detected": https_detected,

        "https_phishing_missed": https_missed,

        "https_phishing_recall": (
            https_detected / https_total
            if https_total else None
        ),

        "http_phishing_total": http_total,

        "http_phishing_detected": http_detected,

        "http_phishing_missed": http_missed,

        "http_phishing_recall": (
            http_detected / http_total
            if http_total else None
        ),

        "confusion_matrix": [
            [int(tp), int(fn)],
            [int(fp), int(tn)]
        ]
    }

    print(
        json.dumps(
            metrics,
            indent=4
        )
    )

    return metrics


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)

    print("EXTERNAL PROTOCOL ABLATION EXPERIMENT")

    print("=" * 65)

    check_files()

    df = load_dataset()

    X = extract_features(df)

    y_true = df["label"].to_numpy()

    results = []

    for model_name, model_path in MODELS.items():

        result = evaluate_model(
            model_name,
            model_path,
            X,
            y_true
        )

        results.append(result)

    # ========================================================
    # 7. SAVE RESULTS
    # ========================================================

    comparison = pd.DataFrame(results)

    csv_path = (
        OUTPUT_DIR
        / "external_ablation_comparison.csv"
    )

    json_path = (
        OUTPUT_DIR
        / "external_ablation_comparison.json"
    )

    comparison.to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ========================================================
    # 8. FINAL COMPARISON
    # ========================================================

    print("\n" + "=" * 100)

    print("FINAL EXTERNAL DIAGNOSTIC COMPARISON")

    print("=" * 100)

    display_columns = [

        "model",

        "features",

        "accuracy",

        "phishing_precision",

        "phishing_recall",

        "phishing_f1",

        "true_phishing_detected",

        "missed_phishing",

        "legitimate_false_positives",

        "https_phishing_missed",

        "http_phishing_missed",

        "roc_auc_phishing"
    ]

    print(
        comparison[
            display_columns
        ].to_string(index=False)
    )

    print("\nProtocol-specific recall:")

    print(
        comparison[
            [
                "model",
                "https_phishing_recall",
                "http_phishing_recall"
            ]
        ].to_string(index=False)
    )

    # ========================================================
    # 9. SAVE AND FINISH
    # ========================================================

    print("\nResults saved:")

    print(csv_path)

    print(json_path)

    print("\nProduction model was not modified.")

    print(
        "\nNOTE: PhiUSIIL is a previously used "
        "external diagnostic dataset, not blind "
        "final validation."
    )


if __name__ == "__main__":

    main()
