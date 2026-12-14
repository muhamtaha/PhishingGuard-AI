
import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_split_report.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "hostname_length_reference.json"
)

MIN_HOSTNAME_SAMPLES = 5


def extract_hostname(url):
    try:
        parsed = urlsplit(str(url).strip())
        return (parsed.hostname or "").lower().rstrip(".")
    except (ValueError, TypeError):
        return ""


def calculate_statistics(values):
    return {
        "sample_count": int(values.count()),
        "mean": round(float(values.mean()), 2),
        "median": round(float(values.median()), 2),
        "p25": round(float(values.quantile(0.25)), 2),
        "p75": round(float(values.quantile(0.75)), 2),
        "p95": round(float(values.quantile(0.95)), 2),
    }


def main():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)

    df = pd.read_csv(SPLIT_FILE)

    required = {"URL", "split"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing required columns: {required - set(df.columns)}"
        )

    # Use training records only.
    train = df[df["split"] == "train"].copy()

    train["hostname"] = train["URL"].apply(extract_hostname)
    train["url_length"] = train["URL"].astype(str).str.len()

    train = train[
        (train["hostname"] != "")
        & (train["url_length"] > 0)
    ].copy()

    # Overall training reference.
    overall = calculate_statistics(train["url_length"])

    hostname_references = {}

    for hostname, group in train.groupby("hostname"):
        if len(group) < MIN_HOSTNAME_SAMPLES:
            continue

        hostname_references[hostname] = calculate_statistics(
            group["url_length"]
        )

    output = {
        "metadata": {
            "source": "domain_split_report.csv",
            "split_used": "train",
            "training_records": int(len(train)),
            "minimum_hostname_samples": MIN_HOSTNAME_SAMPLES,
            "hostname_count": len(hostname_references),
            "description": (
                "Descriptive URL length statistics from training data. "
                "Not a security standard or phishing verdict."
            ),
        },
        "overall": overall,
        "hostnames": hostname_references,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("REFERENCE FILE CREATED")
    print("File:", OUTPUT_FILE)
    print("Training records:", len(train))
    print("Hostnames with 5+ samples:", len(hostname_references))
    print("Overall median URL length:", overall["median"])
    print("Overall P95 URL length:", overall["p95"])


if __name__ == "__main__":
    main()
