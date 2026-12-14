
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python import path
sys.path.insert(0, str(ROOT))

# Correct project paths
DATASET_PATH = (
    ROOT / "machine-learning" / "datasets"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

MODEL_PATH = (
    ROOT / "machine-learning" / "models"
    / "random_forest_features_v2.joblib"
)

SPLIT_PATH = (
    ROOT / "machine-learning" / "datasets"
    / "domain_split_report.csv"
)

OUTPUT_DIR = (
    ROOT / "machine-learning" / "datasets"
    / "external_evaluation_phiusiil"
)

from backend.app.services.url_features_v2 import (
    extract_url_features_v2,
    extract_domain,
)


def get_registered_domain(url):
    try:
        parsed = urlsplit(
            url if "://" in url else "//" + url
        )

        hostname = parsed.hostname

        if not hostname:
            return None

        result = extract_domain(hostname.lower())

        return (
            result.top_domain_under_public_suffix
            or hostname.lower()
        )

    except Exception:
        return None


def calculate_metrics(y_true, y_pred, phishing_scores):

    return {
        "rows_evaluated": int(len(y_true)),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "phishing_precision": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )
        ),

        "phishing_recall": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )
        ),

        "phishing_f1": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )
        ),

        "roc_auc_phishing": float(
            roc_auc_score(
                (y_true == 0).astype(int),
                phishing_scores
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "phishing",
                "legitimate"
            ],
            output_dict=True,
            zero_division=0
        )
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Verify required files
    for path in [
        DATASET_PATH,
        MODEL_PATH,
        SPLIT_PATH
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("Loading PhiUSIIL dataset...")

    df = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label"]
    )

    df = df.dropna(
        subset=["URL", "label"]
    ).copy()

    df["URL"] = (
        df["URL"]
        .astype(str)
        .str.strip()
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["label"]
    )

    df["label"] = df["label"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected labels. Expected 0 and 1."
        )

    print("Total rows:", len(df))
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nLoading frozen Random Forest V2 model...")

    model = joblib.load(MODEL_PATH)

    expected_features = list(
        model.feature_names_in_
    )

    print(
        "Expected feature count:",
        len(expected_features)
    )

    if len(expected_features) != 21:
        raise ValueError(
            "Expected 21 V2 model features."
        )

    # Extract features from URLs only
    print("\nExtracting URL features...")

    feature_rows = []
    valid_indices = []
    errors = []

    for index, url in enumerate(df["URL"]):

        try:
            features = extract_url_features_v2(url)

            if set(features.keys()) != set(expected_features):
                raise ValueError(
                    "Extracted feature names do not match model."
                )

            feature_rows.append(features)
            valid_indices.append(index)

        except Exception as error:

            errors.append({
                "row_index": int(index),
                "url": url,
                "error": str(error)
            })

        if (index + 1) % 25000 == 0:
            print(
                f"Processed {index + 1:,} / {len(df):,}"
            )

    if not feature_rows:
        raise RuntimeError(
            "No valid URLs were extracted."
        )

    X = pd.DataFrame(
        feature_rows
    )[expected_features]

    evaluated = (
        df.iloc[valid_indices]
        .reset_index(drop=True)
    )

    print("\nPredicting with frozen model...")

    predictions = model.predict(X)

    classes = list(model.classes_)

    phishing_index = classes.index(0)

    phishing_scores = (
        model.predict_proba(X)[:, phishing_index]
    )

    y_true = evaluated["label"].to_numpy()

    # Full evaluation
    print("\nCalculating metrics...")

    all_metrics = calculate_metrics(
        y_true,
        predictions,
        phishing_scores
    )

    # Unique URL evaluation
    unique_mask = (
        ~evaluated["URL"].duplicated()
    ).to_numpy()

    unique_metrics = calculate_metrics(
        y_true[unique_mask],
        predictions[unique_mask],
        phishing_scores[unique_mask]
    )

    # Original dataset overlap analysis
    print("\nChecking original dataset overlap...")

    original = pd.read_csv(
        SPLIT_PATH,
        usecols=["URL", "split"]
    )

    external_urls = set(
        evaluated["URL"]
    )

    original_urls = set(
        original["URL"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    train_urls = set(
        original.loc[
            original["split"] == "train",
            "URL"
        ].dropna().astype(str).str.strip()
    )

    test_urls = set(
        original.loc[
            original["split"] == "test",
            "URL"
        ].dropna().astype(str).str.strip()
    )

    external_domains = {
        domain
        for domain in evaluated["URL"].map(
            get_registered_domain
        )
        if domain
    }

    original_domains = {
        domain
        for domain in original["URL"].dropna().astype(str).map(
            get_registered_domain
        )
        if domain
    }

    overlap = {
        "external_unique_urls": len(external_urls),

        "exact_url_overlap_with_original": len(
            external_urls & original_urls
        ),

        "exact_url_overlap_with_train": len(
            external_urls & train_urls
        ),

        "exact_url_overlap_with_test": len(
            external_urls & test_urls
        ),

        "external_registered_domains": len(
            external_domains
        ),

        "registered_domain_overlap_with_original": len(
            external_domains & original_domains
        )
    }

    # Save predictions
    predictions_df = evaluated[
        ["URL", "label"]
    ].copy()

    predictions_df["predicted_label"] = predictions
    predictions_df["phishing_score"] = phishing_scores

    predictions_df["correct"] = (
        predictions_df["label"]
        == predictions_df["predicted_label"]
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "phiusiil_predictions.csv",
        index=False
    )

    # Save invalid URLs
    with open(
        OUTPUT_DIR / "invalid_urls.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            errors,
            file,
            indent=2,
            ensure_ascii=False
        )

    # Complete report
    results = {
        "dataset": "PhiUSIIL Phishing URL Dataset",

        "evaluation_type": "External diagnostic evaluation",

        "label_mapping": {
            "0": "phishing",
            "1": "legitimate"
        },

        "model": "Frozen Random Forest V2",

        "feature_count": len(expected_features),

        "input_rows": int(len(df)),

        "valid_rows": int(len(evaluated)),

        "invalid_rows": len(errors),

        "duplicate_url_rows": int(
            evaluated["URL"].duplicated().sum()
        ),

        "all_rows_metrics": all_metrics,

        "unique_url_metrics": unique_metrics,

        "overlap_analysis": overlap
    }

    with open(
        OUTPUT_DIR / "phiusiil_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n========== EVALUATION RESULTS ==========")

    print(
        json.dumps(
            {
                "all_rows_metrics": all_metrics,
                "unique_url_metrics": unique_metrics,
                "overlap_analysis": overlap,
                "invalid_rows": len(errors)
            },
            indent=2
        )
    )

    print("\nReports saved at:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
