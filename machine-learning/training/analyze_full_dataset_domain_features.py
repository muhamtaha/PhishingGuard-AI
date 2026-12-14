
from pathlib import Path
from collections import Counter
import math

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
    / "full_dataset_domain_feature_analysis.csv"
)

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)


def get_domain_name(url):

    if pd.isna(url):
        return ""

    result = extract_domain(str(url).strip())

    return result.domain.lower()


def calculate_entropy(text):

    if not text:
        return 0.0

    counts = Counter(text)
    total = len(text)

    entropy = 0.0

    for count in counts.values():

        probability = count / total

        entropy -= (
            probability * math.log2(probability)
        )

    return entropy


def calculate_vowel_ratio(text):

    letters = [
        char for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0.0

    vowels = sum(
        char in "aeiou"
        for char in letters
    )

    return vowels / len(letters)


def calculate_repeated_characters(text):

    return sum(
        text[index] == text[index - 1]
        for index in range(1, len(text))
    )


def calculate_transition_ratio(text):

    if len(text) < 2:
        return 0.0

    transitions = sum(
        text[index] != text[index - 1]
        for index in range(1, len(text))
    )

    return transitions / (len(text) - 1)


def calculate_unique_character_ratio(text):

    if not text:
        return 0.0

    return len(set(text)) / len(text)


def main():

    print("=" * 65)
    print("PHISHINGGUARD AI - FULL DATASET DOMAIN ANALYSIS")
    print("=" * 65)

    if not INPUT_PATH.exists():

        print("\nERROR: Dataset not found:")
        print(INPUT_PATH)

        return

    print("\nLoading dataset...")

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "URL",
        "ClassLabel"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        print("\nERROR: Missing columns:", missing_columns)

        return

    df = df.dropna(
        subset=["URL", "ClassLabel"]
    ).copy()

    df["ClassLabel"] = pd.to_numeric(
        df["ClassLabel"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["ClassLabel"]
    ).copy()

    df["ClassLabel"] = df["ClassLabel"].astype(int)

    print("Records:", len(df))

    print("\nExtracting domain names...")

    df["domain_name"] = df["URL"].apply(
        get_domain_name
    )

    df["domain_name"] = (
        df["domain_name"]
        .fillna("")
        .astype(str)
    )

    valid_domains = df["domain_name"].ne("")

    print(
        "Valid extracted domains:",
        valid_domains.sum()
    )

    print(
        "Empty extracted domains:",
        (~valid_domains).sum()
    )

    print("\nCalculating experimental features...")

    domains = df["domain_name"]

    df["domain_length"] = domains.str.len()

    df["character_entropy"] = domains.apply(
        calculate_entropy
    )

    df["vowel_ratio"] = domains.apply(
        calculate_vowel_ratio
    )

    df["repeated_character_count"] = domains.apply(
        calculate_repeated_characters
    )

    df["character_transition_ratio"] = domains.apply(
        calculate_transition_ratio
    )

    df["unique_character_ratio"] = domains.apply(
        calculate_unique_character_ratio
    )

    df["hyphen_count"] = domains.str.count("-")

    df["digit_count"] = domains.str.count(r"\d")

    feature_columns = [
        "domain_length",
        "character_entropy",
        "vowel_ratio",
        "repeated_character_count",
        "character_transition_ratio",
        "unique_character_ratio",
        "hyphen_count",
        "digit_count"
    ]

    print("\nLABEL DISTRIBUTION")
    print("-" * 45)

    print(
        df["ClassLabel"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nFEATURE STATISTICS BY LABEL")
    print("-" * 45)

    statistics = (
        df[valid_domains]
        .groupby("ClassLabel")[feature_columns]
        .agg(["mean", "median", "min", "max"])
        .round(4)
    )

    print(statistics.to_string())

    print("\nMISSING FEATURE VALUES")
    print("-" * 45)

    print(
        df[feature_columns]
        .isna()
        .sum()
        .to_string()
    )

    print("\nUNIQUE DOMAIN COUNTS BY LABEL")
    print("-" * 45)

    print(
        df[valid_domains]
        .groupby("ClassLabel")["domain_name"]
        .nunique()
        .to_string()
    )

    print("\nFEATURE OVERLAP CHECK")
    print("-" * 45)

    phishing = df[
        (df["ClassLabel"] == 0) & valid_domains
    ]

    legitimate = df[
        (df["ClassLabel"] == 1) & valid_domains
    ]

    for column in feature_columns:

        phishing_values = set(
            phishing[column].dropna().round(4)
        )

        legitimate_values = set(
            legitimate[column].dropna().round(4)
        )

        common_values = (
            phishing_values & legitimate_values
        )

        print(f"\n{column}")

        print(
            "Phishing distinct values:",
            len(phishing_values)
        )

        print(
            "Legitimate distinct values:",
            len(legitimate_values)
        )

        print(
            "Shared values:",
            len(common_values)
        )

    print("\nSaving analysis...")

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOutput file:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
