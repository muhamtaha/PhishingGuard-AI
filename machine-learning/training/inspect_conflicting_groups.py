
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress

import pandas as pd
import tldextract


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "conflicting_groups_detailed.csv"
)

extract_domain = tldextract.TLDExtract(suffix_list_urls=())


def get_group_identifier(raw_url):
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None, None

    try:
        url = raw_url.strip()

        if "://" not in url:
            url = "https://" + url

        hostname = urlsplit(url).hostname

        if not hostname:
            return None, None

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

    except (ValueError, TypeError):
        return None, None


def main():
    print("=" * 60)
    print("PHISHINGGUARD AI - CONFLICTING GROUP INVESTIGATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    required_columns = {"URL", "ClassLabel"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain URL and ClassLabel columns.")

    identifiers = df["URL"].apply(get_group_identifier)

    df["group_identifier"] = identifiers.apply(lambda x: x[0])
    df["identifier_type"] = identifiers.apply(lambda x: x[1])

    grouped = (
        df.dropna(subset=["group_identifier"])
        .groupby("group_identifier")
        .agg(
            record_count=("ClassLabel", "size"),
            unique_labels=("ClassLabel", "nunique")
        )
    )

    conflicting_ids = grouped[
        grouped["unique_labels"] > 1
    ].index

    details = df[
        df["group_identifier"].isin(conflicting_ids)
    ].copy()

    details = details.sort_values(
        ["group_identifier", "ClassLabel"]
    )

    details.to_csv(OUTPUT_FILE, index=False)

    print(f"\nConflicting groups: {len(conflicting_ids)}")
    print(f"Records in conflicting groups: {len(details)}")

    print("\nGROUP SUMMARY")
    print("-" * 60)

    for group_id in conflicting_ids:
        group = details[
            details["group_identifier"] == group_id
        ]

        print(f"\nGroup: {group_id}")
        print(f"Type: {group['identifier_type'].iloc[0]}")
        print(f"Records: {len(group)}")
        print("Label counts:")
        print(group["ClassLabel"].value_counts().to_string())

        print("\nSample URLs:")
        for _, record in group.head(10).iterrows():
            print(
                f"  Label {record['ClassLabel']}: "
                f"{record['URL']}"
            )

    print("\n" + "=" * 60)
    print("INVESTIGATION COMPLETED")
    print("=" * 60)
    print(f"Saved report: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
