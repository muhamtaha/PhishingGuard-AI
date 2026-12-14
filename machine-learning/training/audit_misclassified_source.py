
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ERROR_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_errors.csv"
)

SOURCE_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "misclassified_source_audit.csv"
)


def main():

    print("=" * 65)
    print("SOURCE DATASET AUDIT")
    print("=" * 65)

    errors = pd.read_csv(ERROR_FILE)
    source = pd.read_csv(SOURCE_FILE)

    if "URL" not in source.columns:
        raise ValueError("URL column missing from source dataset.")

    if "ClassLabel" not in source.columns:
        raise ValueError("ClassLabel column missing from source dataset.")

    # Preserve original source records.
    source = source.copy()

    # Match original URLs against the error report.
    source["_url_match"] = (
        source["URL"].astype(str).str.strip()
    )

    errors["_url_match"] = (
        errors["URL_dataset"].astype(str).str.strip()
    )

    audit = errors.merge(
        source,
        on="_url_match",
        how="left",
        suffixes=("_error", "_source"),
    )

    audit["source_match_found"] = audit["URL"].notna()

    print("\nTotal model errors:", len(errors))

    print(
        "Errors matched to original source:",
        audit["source_match_found"].sum()
    )

    print(
        "Errors without exact URL match:",
        (~audit["source_match_found"]).sum()
    )

    # Compare labels.
    audit["label_agreement"] = (
        audit["ClassLabel"] == audit["actual_label"]
        if "actual_label" in audit.columns
        else audit["ClassLabel"] == audit["actual_class"].map({
            "Phishing": 0,
            "Legitimate": 1,
        })
    )

    print("\nLABEL COMPARISON")
    print("-" * 65)

    print(
        audit["label_agreement"].value_counts(
            dropna=False
        ).to_string()
    )

    # Display useful columns.
    display_columns = [
        "URL_dataset",
        "group_identifier_dataset",
        "actual_class",
        "predicted_class",
        "URL",
        "ClassLabel",
        "source_match_found",
        "label_agreement",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in audit.columns
    ]

    print("\nSOURCE RECORD DETAILS")
    print("-" * 65)

    print(
        audit[available_columns].to_string(index=False)
    )

    audit.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nAudit saved:")
    print(OUTPUT_FILE)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()