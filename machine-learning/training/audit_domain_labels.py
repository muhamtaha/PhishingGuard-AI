
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress

import pandas as pd
import tldextract

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_label_audit_v2.csv"
)

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)


def get_group_identifier(url):

    if pd.isna(url):
        return ""

    raw_url = str(url).strip()

    if not raw_url:
        return ""

    if "://" not in raw_url:
        raw_url = "https://" + raw_url

    try:
        hostname = urlsplit(raw_url).hostname

        if not hostname:
            return ""

        hostname = hostname.lower().rstrip(".")

        # Preserve IP addresses as their own groups
        try:
            return str(ipaddress.ip_address(hostname))
        except ValueError:
            pass

        # Extract registered domain
        result = extract_domain(hostname)

        registered_domain = (
            result.top_domain_under_public_suffix
        )

        if registered_domain:
            return registered_domain.lower()

        # Preserve hostname when no public suffix is recognized
        return hostname

    except ValueError:
        return ""


def main():

    print("=" * 60)
    print("PHISHINGGUARD AI - DOMAIN/IP LABEL AUDIT V2")
    print("=" * 60)

    df = pd.read_csv(INPUT_PATH)

    df = df.dropna(
        subset=["URL", "ClassLabel"]
    ).copy()

    print("\nOriginal records:", len(df))

    df["group_identifier"] = df["URL"].apply(
        get_group_identifier
    )

    failures = df[
        df["group_identifier"] == ""
    ]

    valid = df[
        df["group_identifier"] != ""
    ].copy()

    print("\nEXTRACTION SUMMARY")
    print("-" * 40)

    print("Valid group identifiers:", len(valid))
    print("Failed records:", len(failures))

    print(
        "Success percentage:",
        round(len(valid) / len(df) * 100, 2),
        "%"
    )

    # Identify IP addresses
    def is_ip(value):

        try:
            ipaddress.ip_address(value)
            return True
        except ValueError:
            return False

    valid["identifier_type"] = (
        valid["group_identifier"]
        .apply(
            lambda value:
            "IP" if is_ip(value) else "DOMAIN"
        )
    )

    print("\nIDENTIFIER TYPES")
    print("-" * 40)

    print(
        valid["identifier_type"]
        .value_counts()
        .to_string()
    )

    print("\nLABEL DISTRIBUTION")
    print("-" * 40)

    print(
        valid["ClassLabel"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nGROUP STATISTICS")
    print("-" * 40)

    grouped = (
        valid.groupby("group_identifier")
        .agg(
            record_count=("ClassLabel", "size"),
            unique_labels=("ClassLabel", "nunique"),
            phishing_count=(
                "ClassLabel",
                lambda x: (x == 0).sum()
            ),
            legitimate_count=(
                "ClassLabel",
                lambda x: (x == 1).sum()
            )
        )
        .reset_index()
    )

    print("Unique groups:", len(grouped))

    print(
        "Groups appearing once:",
        (grouped["record_count"] == 1).sum()
    )

    print(
        "Groups appearing multiple times:",
        (grouped["record_count"] > 1).sum()
    )

    conflicting = grouped[
        grouped["unique_labels"] > 1
    ]

    print(
        "Groups with conflicting labels:",
        len(conflicting)
    )

    print(
        "Records in conflicting groups:",
        conflicting["record_count"].sum()
    )

    print("\nTOP 15 REPEATED GROUPS")
    print("-" * 40)

    print(
        grouped.sort_values(
            "record_count",
            ascending=False
        )
        .head(15)
        .to_string(index=False)
    )

    # Save detailed audit
    grouped.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("AUDIT V2 COMPLETED")
    print("=" * 60)

    print("\nSaved report:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
