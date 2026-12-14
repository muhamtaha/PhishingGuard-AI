

from pathlib import Path
import sys
import ipaddress
from urllib.parse import urlsplit

import joblib
import pandas as pd
import tldextract

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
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


DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"

MODEL_FILE = MODEL_DIR / "domain_based_random_forest.joblib"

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


def get_registered_domain(url):
    """
    Return a grouping identifier for an IP address or registered domain.

    IP addresses are grouped by IP, ignoring their port and URL path.
    Domain URLs are grouped by registered domain.
    """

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

    # Handle IP addresses separately.
    try:
        ip = ipaddress.ip_address(hostname)
        return "IP:" + str(ip)
    except ValueError:
        pass

    # Extract registered domain.
    extracted = tldextract.extract(hostname)

    if extracted.domain and extracted.suffix:
        return (
            "DOMAIN:"
            + extracted.domain
            + "."
            + extracted.suffix
        )

    return None


def main():

    print("Loading dataset...")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

    print("Original records:", len(df))

    print("\nExtracting IP addresses and registered domains...")

    df["registered_domain"] = df["URL"].apply(
        get_registered_domain
    )

    missing_domains = df["registered_domain"].isna().sum()

    print("Records without grouping identifier:", missing_domains)

    # Show excluded record distribution before removing anything.
    excluded_df = df[df["registered_domain"].isna()]

    if len(excluded_df) > 0:
        print("\nExcluded record label distribution:")
        print(excluded_df["ClassLabel"].value_counts())

        print("\nFirst 10 excluded URLs:")
        print(
            excluded_df[["URL", "ClassLabel"]]
            .head(10)
            .to_string(index=False)
        )

    # Keep only records for which a grouping identifier was found.
    df = df.dropna(subset=["registered_domain"]).copy()

    print("\nRecords retained:", len(df))

    print(
        "Unique IP/domain groups:",
        df["registered_domain"].nunique()
    )

    print("\nGrouping identifier distribution:")

    print(
        df["registered_domain"]
        .str.split(":")
        .str[0]
        .value_counts()
    )

    print("\nClass distribution:")

    print(df["ClassLabel"].value_counts().sort_index())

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

    if not feature_records:
        raise ValueError("No valid URL features could be extracted.")

    features_df = pd.DataFrame(feature_records)

    df = df.loc[valid_indices].copy()

    X = features_df[FEATURE_COLUMNS]

    y = df["ClassLabel"].astype(int)

    groups = df["registered_domain"]

    print("\nFinal evaluation dataset:")

    print("Records:", len(X))
    print("Unique groups:", groups.nunique())

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    # Group-aware split: the same IP/domain group cannot appear
    # in both training and testing sets.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\nSplit information:")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Overlapping groups:", len(overlap))

    if overlap:
        raise RuntimeError(
            "Data leakage detected: groups overlap between splits."
        )

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("Model training completed.")

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    # ClassLabel 0 represents phishing.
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

    print("\nDOMAIN-BASED EVALUATION RESULTS")

    print("-------------------------------")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {phishing_precision:.4f}")
    print(f"Phishing Recall: {phishing_recall:.4f}")
    print(f"Phishing F1 Score: {phishing_f1:.4f}")

    print("\nConfusion Matrix (labels: 0, 1):")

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

    print("\nModel saved to:")
    print(MODEL_FILE)


if __name__ == "__main__":
    main()
