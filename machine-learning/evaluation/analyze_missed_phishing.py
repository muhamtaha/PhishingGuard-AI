
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features

RESULTS_FILE = PROJECT_ROOT / "machine-learning/evaluation/phiusiil_external_predictions.csv"

FEATURES = [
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


def main():
    df = pd.read_csv(RESULTS_FILE)

    missed = df[
        (df["label"] == 0) &
        (df["predicted_label"] == 1)
    ].copy()

    detected = df[
        (df["label"] == 0) &
        (df["predicted_label"] == 0)
    ].copy()

    print("Missed phishing URLs:", len(missed))
    print("Detected phishing URLs:", len(detected))

    def extract_group_features(data):
        records = []

        for url in data["URL"]:
            try:
                records.append(extract_url_features(url))
            except (ValueError, TypeError):
                continue

        return pd.DataFrame(records)

    missed_features = extract_group_features(missed)
    detected_features = extract_group_features(detected)

    print("\nFEATURE COMPARISON: MISSED VS DETECTED PHISHING")

    comparison = pd.DataFrame({
        "Missed mean": missed_features[FEATURES].mean(),
        "Detected mean": detected_features[FEATURES].mean(),
        "Missed median": missed_features[FEATURES].median(),
        "Detected median": detected_features[FEATURES].median(),
    })

    print(comparison.round(3).to_string())


if __name__ == "__main__":
    main()
