
from pathlib import Path
import sys
import ipaddress
from urllib.parse import urlsplit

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


def get_group_identifier(url):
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


def evaluate_model(name, X_train, X_test, y_train, y_test):

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    f1 = f1_score(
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

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {precision:.4f}")
    print(f"Phishing Recall: {recall:.4f}")
    print(f"Phishing F1: {f1:.4f}")

    print("\nConfusion Matrix (labels: 0, 1):")
    print(matrix)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_FILE)

    print("Original records:", len(df))

    print("\nExtracting IP/domain groups...")

    df["group"] = df["URL"].apply(get_group_identifier)

    missing_groups = df["group"].isna().sum()

    print("Records without group:", missing_groups)

    df = df.dropna(subset=["group"]).copy()

    print("Records retained:", len(df))
    print("Unique groups:", df["group"].nunique())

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

    df = df.loc[valid_indices].copy()

    X = pd.DataFrame(feature_records)[FEATURE_COLUMNS]
    y = df["ClassLabel"].astype(int)
    groups = df["group"]

    print("\nFinal dataset records:", len(X))
    print("Unique groups:", groups.nunique())

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    print("\nCreating group-aware train/test split...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Overlapping groups:", len(overlap))

    if overlap:
        raise RuntimeError("Group overlap detected!")

    print("\nRunning HTTPS ablation experiment...")

    results_all = evaluate_model(
        "MODEL A: ALL 14 FEATURES",
        X_train,
        X_test,
        y_train,
        y_test,
    )

    X_train_without_https = X_train.drop(
        columns=["uses_https"]
    )

    X_test_without_https = X_test.drop(
        columns=["uses_https"]
    )

    results_without_https = evaluate_model(
        "MODEL B: WITHOUT HTTPS (13 FEATURES)",
        X_train_without_https,
        X_test_without_https,
        y_train,
        y_test,
    )

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)

    comparison = pd.DataFrame(
        [
            results_all,
            results_without_https,
        ],
        index=["All 14 features", "Without HTTPS"],
    )

    print(comparison.round(4))

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
