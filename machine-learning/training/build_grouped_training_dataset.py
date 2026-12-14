
from pathlib import Path
import sys
import ipaddress
from urllib.parse import urlsplit

import pandas as pd
import tldextract

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features


INPUT_FILE = (
    PROJECT_ROOT / "machine-learning" / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "machine-learning" / "datasets"
    / "grouped_training_dataset.csv"
)

REJECTED_FILE = (
    PROJECT_ROOT / "machine-learning" / "datasets"
    / "grouped_rejected_records.csv"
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

extract_domain = tldextract.TLDExtract(suffix_list_urls=())


def get_group_identifier(raw_url):
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("URL is empty or invalid.")

    url = raw_url.strip()

    if "://" not in url:
        url = "https://" + url

    hostname = urlsplit(url).hostname

    if not hostname:
        raise ValueError("Could not extract hostname.")

    hostname = hostname.lower().rstrip(".")

    try:
        ip = ipaddress.ip_address(hostname)
        return str(ip), "IP"
    except ValueError:
        pass

    result = extract_domain(hostname)

    if result.top_domain_under_public_suffix:
        return result.top_domain_under_public_suffix, "DOMAIN"

    return hostname, "DOMAIN"


def main():
    print("=" * 60)
    print("PHISHINGGUARD AI - GROUPED DATASET BUILDER")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    if not {"URL", "ClassLabel"}.issubset(df.columns):
        raise ValueError("URL or ClassLabel column is missing.")

    records = []
    rejected = []

    print("\nOriginal records:", len(df))

    for index, row in df.iterrows():
        try:
            url = row["URL"]
            label = int(row["ClassLabel"])

            if label not in (0, 1):
                raise ValueError("Invalid class label.")

            features = extract_url_features(url)

            if list(features.keys()) != FEATURE_COLUMNS:
                raise ValueError("Unexpected feature structure.")

            group_identifier, identifier_type = (
                get_group_identifier(url)
            )

            records.append({
                "URL": url,
                **features,
                "ClassLabel": label,
                "group_identifier": group_identifier,
                "identifier_type": identifier_type,
                "source_row_index": index,
            })

        except (ValueError, TypeError) as error:
            rejected.append({
                "source_row_index": index,
                "URL": row["URL"],
                "ClassLabel": row["ClassLabel"],
                "rejection_reason": str(error),
            })

        if (index + 1) % 10000 == 0:
            print(f"Processed {index + 1} records...")

    columns = (
        ["URL"]
        + FEATURE_COLUMNS
        + ["ClassLabel", "group_identifier",
           "identifier_type", "source_row_index"]
    )

    result = pd.DataFrame(records, columns=columns)

    rejected_df = pd.DataFrame(
        rejected,
        columns=[
            "source_row_index",
            "URL",
            "ClassLabel",
            "rejection_reason",
        ],
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)
    rejected_df.to_csv(REJECTED_FILE, index=False)

    print("\nDATASET BUILD SUMMARY")
    print("-" * 60)
    print("Original records:", len(df))
    print("Accepted records:", len(result))
    print("Rejected records:", len(rejected_df))
    print("Dataset shape:", result.shape)

    print("\nLabel distribution:")
    print(result["ClassLabel"].value_counts().sort_index())

    print("\nIdentifier types:")
    print(result["identifier_type"].value_counts())

    print("\nUnique groups:", result["group_identifier"].nunique())

    print("\nSaved dataset:")
    print(OUTPUT_FILE)

    print("\nSaved rejection audit:")
    print(REJECTED_FILE)

    print("\nBUILD COMPLETED")


if __name__ == "__main__":
    main()
