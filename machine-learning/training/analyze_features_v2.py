
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "machine-learning" / "datasets"

IMPORTANCE_FILE = DATASET_DIR / "features_v2_importance.csv"

PREDICTIONS_FILE = (
    DATASET_DIR / "features_v2_test_predictions.csv"
)

importance = pd.read_csv(IMPORTANCE_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)

# Feature importance
print("\nTOP V2 FEATURES")
print("=" * 55)

print(importance.head(21).to_string(index=False))

# Incorrect predictions
errors = predictions[
    predictions["prediction_correct"] == False
].copy()

false_negatives = errors[
    (errors["ClassLabel"] == 0)
    & (errors["predicted_label"] == 1)
]

false_positives = errors[
    (errors["ClassLabel"] == 1)
    & (errors["predicted_label"] == 0)
]

print("\nERROR SUMMARY")
print("=" * 55)

print("Total test records:", len(predictions))
print("Total errors:", len(errors))
print("Missed phishing:", len(false_negatives))
print("False alarms:", len(false_positives))

print("\nMISSED PHISHING URLS")
print("=" * 55)

for _, row in false_negatives.iterrows():
    print(
        f"URL: {row['URL']}\n"
        f"Group: {row['group_identifier']}\n"
        f"Identifier type: {row['identifier_type']}\n"
    )

print("\nFALSE POSITIVE URLS")
print("=" * 55)

for _, row in false_positives.iterrows():
    print(
        f"URL: {row['URL']}\n"
        f"Group: {row['group_identifier']}\n"
        f"Identifier type: {row['identifier_type']}\n"
    )

# Save error records separately.
errors.to_csv(
    DATASET_DIR / "features_v2_errors.csv",
    index=False,
)

print("\nSaved: features_v2_errors.csv")
