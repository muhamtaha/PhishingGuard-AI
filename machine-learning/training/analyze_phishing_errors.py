
import sys
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.services.url_features_v2 import (
    extract_url_features_v2,
)

DATA = ROOT / "machine-learning" / "datasets"
RESULTS = DATA / "external_evaluation_phiusiil"

INPUT = RESULTS / "phiusiil_domain_disjoint_predictions.csv"

df = pd.read_csv(INPUT)

# Keep only actual phishing URLs
phishing = df[df["label"] == 0].copy()

print("Actual phishing URLs:", len(phishing))

rows = []

for index, row in enumerate(phishing.itertuples(index=False)):
    try:
        features = extract_url_features_v2(row.URL)

        features["prediction"] = (
            "detected"
            if row.predicted_label == 0
            else "missed"
        )

        features["phishing_score"] = row.phishing_score

        rows.append(features)

    except Exception as error:
        print("Extraction error:", error)

    if (index + 1) % 10000 == 0:
        print("Processed:", index + 1)

features_df = pd.DataFrame(rows)

# Compare detected and missed phishing URLs
comparison = features_df.groupby("prediction").mean(
    numeric_only=True
).T

comparison["absolute_difference"] = (
    comparison["missed"] - comparison["detected"]
)

comparison["relative_difference_percent"] = (
    comparison["absolute_difference"]
    / comparison["detected"].abs().replace(0, float("nan"))
) * 100

comparison = comparison.sort_values(
    "absolute_difference",
    key=lambda column: column.abs(),
    ascending=False
)

print("\nFEATURE COMPARISON:")
print(comparison.to_string())

comparison.to_csv(
    RESULTS / "phishing_feature_comparison.csv"
)

# Save missed phishing examples with their features
missed = features_df[
    features_df["prediction"] == "missed"
]

missed.to_csv(
    RESULTS / "missed_phishing_feature_analysis.csv",
    index=False
)

summary = {
    "total_phishing": len(phishing),
    "detected_phishing": int(
        (features_df["prediction"] == "detected").sum()
    ),
    "missed_phishing": int(
        (features_df["prediction"] == "missed").sum()
    ),
    "features_analyzed": len(
        [c for c in features_df.columns
         if c not in ["prediction", "phishing_score"]]
    ),
}

with open(
    RESULTS / "phishing_error_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=2)

print("\nSUMMARY:")
print(json.dumps(summary, indent=2))

print("\nAnalysis files saved in:")
print(RESULTS)
