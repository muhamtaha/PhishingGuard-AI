
from pathlib import Path
import sys
import ipaddress
from urllib.parse import urlsplit

import pandas as pd
import tldextract

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features

TRAINING_FILE = PROJECT_ROOT / "machine-learning/datasets/cleaned_dataset.csv"
EXTERNAL_FILE = PROJECT_ROOT / "machine-learning/datasets/PhiUSIIL_Phishing_URL_Dataset.csv"

FEATURES = [
    "url_length", "hostname_length", "path_length", "query_length",
    "num_dots", "num_subdomains", "num_hyphens", "num_at_symbols",
    "num_digits", "num_special_chars", "query_parameter_count",
    "uses_https", "has_ip_address", "has_suspicious_keyword",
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
        return "IP:" + str(ipaddress.ip_address(hostname))
    except ValueError:
        pass

    extracted = tldextract.extract(hostname)

    if extracted.domain and extracted.suffix:
        return "DOMAIN:" + extracted.domain + "." + extracted.suffix

    return None


def extract_features(df, url_col, label_col):
    records = []

    for _, row in df.iterrows():
        try:
            features = extract_url_features(row[url_col])
            features["label"] = int(row[label_col])
            records.append(features)
        except (ValueError, TypeError):
            continue

    return pd.DataFrame(records)


def main():
    print("Loading datasets...")

    training = pd.read_csv(TRAINING_FILE, usecols=["URL", "ClassLabel"])
    external = pd.read_csv(EXTERNAL_FILE, usecols=["URL", "label"])

    training = training.dropna(subset=["URL", "ClassLabel"]).copy()
    external = external.dropna(subset=["URL", "label"]).copy()

    external["label"] = pd.to_numeric(external["label"], errors="coerce")
    external = external.dropna(subset=["label"]).copy()
    external = external[external["label"].isin([0, 1])].copy()
    external["label"] = external["label"].astype(int)

    training["normalized_url"] = training["URL"].apply(normalize_url)
    external["normalized_url"] = external["URL"].apply(normalize_url)

    external = external.drop_duplicates("normalized_url").copy()

    training_urls = set(training["normalized_url"])
    external = external[
        ~external["normalized_url"].isin(training_urls)
    ].copy()

    print("Checking registered-domain overlap...")

    training_domains = set(
        training["URL"].apply(get_registered_domain).dropna()
    )

    external["registered_domain"] = external["URL"].apply(
        get_registered_domain
    )

    external = external.dropna(subset=["registered_domain"]).copy()

    external = external[
        ~external["registered_domain"].isin(training_domains)
    ].copy()

    print("Independent external records:", len(external))
    print("Independent external domains:", external["registered_domain"].nunique())

    print("\nExtracting features...")

    train_features = extract_features(training, "URL", "ClassLabel")
    external_features = extract_features(external, "URL", "label")

    for label, name in [(0, "Phishing"), (1, "Legitimate")]:
        train_group = train_features[train_features["label"] == label]
        external_group = external_features[external_features["label"] == label]

        print(f"\n{'=' * 15} {name} {'=' * 15}")

        comparison = pd.DataFrame({
            "Training mean": train_group[FEATURES].mean(),
            "External mean": external_group[FEATURES].mean(),
            "Training median": train_group[FEATURES].median(),
            "External median": external_group[FEATURES].median(),
        })

        print(comparison.round(3).to_string())


if __name__ == "__main__":
    main()
