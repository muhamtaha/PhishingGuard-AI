
from pathlib import Path
import sys
import ipaddress
from urllib.parse import urlsplit

import joblib
import pandas as pd
import tldextract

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

from backend.app.services.url_features import extract_url_features


EXTERNAL_DATASET = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

TRAINING_DATASET = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "models"
    / "domain_based_random_forest.joblib"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "evaluation"
    / "phiusiil_external_predictions.csv"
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


def normalize_url(url):
    return str(url).strip().lower()


def get_registered_domain(url):
    url = str(url).strip()

    if not url:
        return None

    if "://" not in url:
        url = "http://" + url

    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return None

    if not hostname:
        return None

    hostname = hostname.lower()

    try:
        ip = ipaddress.ip_address(hostname)
        return "IP:" + str(ip)
    except ValueError:
        pass

    extracted = tldextract.extract(hostname)

    if extracted.domain and extracted.suffix:
        return "DOMAIN:" + extracted.domain + "." + extracted.suffix

    return None


def main():

    print("Loading external dataset...")

    if not EXTERNAL_DATASET.exists():
        raise FileNotFoundError(EXTERNAL_DATASET)

    if not TRAINING_DATASET.exists():
        raise FileNotFoundError(TRAINING_DATASET)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    df = pd.read_csv(
        EXTERNAL_DATASET,
        usecols=["URL", "label"]
    )

    print("Original external records:", len(df))

    # Remove missing URLs and labels.
    df = df.dropna(subset=["URL", "label"]).copy()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"]).copy()

    # PhiUSIIL labels: 0 = phishing, 1 = legitimate.
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    df["normalized_url"] = df["URL"].apply(normalize_url)

    df = df[df["normalized_url"] != ""].copy()

    # Remove duplicate URLs.
    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["normalized_url"]
    ).copy()

    duplicates_removed = before_duplicates - len(df)

    print("Duplicate URLs removed:", duplicates_removed)

    # Load URLs from the original training dataset.
    training_df = pd.read_csv(
        TRAINING_DATASET,
        usecols=["URL"]
    )

    training_urls = set(
        training_df["URL"]
        .dropna()
        .apply(normalize_url)
    )

    # Remove exact URL overlap.
    exact_overlap_mask = df["normalized_url"].isin(training_urls)

    exact_overlap_removed = int(exact_overlap_mask.sum())

    df = df[~exact_overlap_mask].copy()

    print("Exact training URL overlaps removed:", exact_overlap_removed)

    # Identify registered domains in the training dataset.
    print("\nChecking registered-domain overlap...")

    training_domains = set(
        training_df["URL"]
        .dropna()
        .apply(get_registered_domain)
        .dropna()
    )

    df["registered_domain"] = df["URL"].apply(
        get_registered_domain
    )

    missing_domains = int(
        df["registered_domain"].isna().sum()
    )

    # Remove records without a usable domain identifier.
    df = df.dropna(
        subset=["registered_domain"]
    ).copy()

    # Remove domains already present in the training dataset.
    shared_domain_mask = df["registered_domain"].isin(
        training_domains
    )

    shared_domain_removed = int(shared_domain_mask.sum())

    df = df[~shared_domain_mask].copy()

    print("Records without domain identifier:", missing_domains)
    print("Shared-domain records removed:", shared_domain_removed)

    print("\nRemaining external records:", len(df))

    print("\nExternal class distribution:")
    print(df["label"].value_counts().sort_index())

    if df.empty:
        raise ValueError(
            "No records remain after removing overlapping URLs and domains."
        )

    # Extract only the project's own 14 URL features.
    print("\nExtracting URL features...")

    feature_records = []
    valid_indices = []

    for index, row in df.iterrows():

        try:
            features = extract_url_features(row["URL"])

            feature_records.append(features)
            valid_indices.append(index)

        except (ValueError, TypeError):
            continue

    feature_failures = len(df) - len(feature_records)

    df = df.loc[valid_indices].copy()

    if not feature_records:
        raise ValueError(
            "No valid URL features could be extracted."
        )

    features_df = pd.DataFrame(feature_records)

    missing_features = set(FEATURE_COLUMNS) - set(
        features_df.columns
    )

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X = features_df[FEATURE_COLUMNS]
    y_true = df["label"].astype(int)

    print("Feature extraction failures:", feature_failures)
    print("Final evaluation records:", len(X))
    print("Unique external domains:", df["registered_domain"].nunique())

    # Load the existing trained model. Do not retrain it.
    print("\nLoading existing trained model...")

    model = joblib.load(MODEL_FILE)

    if model.n_features_in_ != len(FEATURE_COLUMNS):
        raise ValueError(
            "Model feature count does not match the 14 expected features."
        )

    print("Model loaded successfully.")

    # Generate predictions.
    print("\nRunning external evaluation...")

    predictions = model.predict(X)

    # Phishing is class 0.
    accuracy = accuracy_score(y_true, predictions)

    phishing_precision = precision_score(
        y_true,
        predictions,
        pos_label=0,
        zero_division=0
    )

    phishing_recall = recall_score(
        y_true,
        predictions,
        pos_label=0,
        zero_division=0
    )

    phishing_f1 = f1_score(
        y_true,
        predictions,
        pos_label=0,
        zero_division=0
    )

    print("\nPHIUSIIL EXTERNAL EVALUATION")
    print("--------------------------------")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {phishing_precision:.4f}")
    print(f"Phishing Recall: {phishing_recall:.4f}")
    print(f"Phishing F1 Score: {phishing_f1:.4f}")

    print("\nConfusion Matrix (labels: 0, 1):")

    print(
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0
        )
    )

    # Save predictions for later analysis.
    results = df[
        ["URL", "registered_domain", "label"]
    ].copy()

    results["predicted_label"] = predictions

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nPrediction results saved to:")
    print(OUTPUT_FILE)

    print("\nExternal evaluation completed.")


if __name__ == "__main__":
    main()
