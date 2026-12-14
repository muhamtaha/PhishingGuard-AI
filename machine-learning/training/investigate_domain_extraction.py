
from pathlib import Path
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
    / "domain_extraction_failures.csv"
)

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)


def inspect_url(url):

    if pd.isna(url):
        return None

    result = extract_domain(str(url).strip())

    return result


def main():

    print("=" * 60)
    print("DOMAIN EXTRACTION FAILURE INVESTIGATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_PATH)

    print("\nOriginal records:", len(df))

    results = df["URL"].apply(inspect_url)

    df["extracted_domain"] = results.apply(
        lambda x: x.domain if x else ""
    )

    df["extracted_suffix"] = results.apply(
        lambda x: x.suffix if x else ""
    )

    df["registered_domain"] = results.apply(
        lambda x: (
            x.top_domain_under_public_suffix
            if x else ""
        )
    )

    failures = df[
        df["registered_domain"].fillna("") == ""
    ].copy()

    successful = len(df) - len(failures)

    print("\nEXTRACTION SUMMARY")
    print("-" * 40)

    print("Successful extraction:", successful)
    print("Failed extraction:", len(failures))

    print(
        "Success percentage:",
        round(successful / len(df) * 100, 2),
        "%"
    )

    print("\nFAILURES BY LABEL")
    print("-" * 40)

    print(
        failures["ClassLabel"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nCOMMON FAILURE PATTERNS")
    print("-" * 40)

    print(
        failures["extracted_domain"]
        .value_counts()
        .head(15)
        .to_string()
    )

    print("\nSAMPLE FAILED URLS")
    print("-" * 40)

    print(
        failures[
            ["URL", "ClassLabel",
             "extracted_domain", "extracted_suffix"]
        ]
        .head(30)
        .to_string(index=False)
    )

    failures.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("INVESTIGATION COMPLETED")
    print("=" * 60)

    print("\nFailure report saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
