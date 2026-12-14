
import sys
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.services.url_features_v2 import extract_domain

DATA = ROOT / "machine-learning/datasets"
RESULTS = DATA / "external_evaluation_phiusiil"

predictions_path = RESULTS / "phiusiil_predictions.csv"
split_path = DATA / "domain_split_report.csv"

predictions = pd.read_csv(predictions_path)
original = pd.read_csv(split_path, usecols=["URL"])

def registered_domain(url):
    try:
        from urllib.parse import urlsplit

        hostname = urlsplit(
            url if "://" in url else "//" + url
        ).hostname

        if not hostname:
            return None

        result = extract_domain(hostname.lower())
        return (
            result.top_domain_under_public_suffix
            or hostname.lower()
        )
    except Exception:
        return None

print("Extracting registered domains...")

predictions["registered_domain"] = (
    predictions["URL"].map(registered_domain)
)

original_domains = {
    domain
    for domain in original["URL"].dropna().astype(str).map(
        registered_domain
    )
    if domain
}

predictions = predictions.dropna(
    subset=["registered_domain"]
)

clean = predictions[
    ~predictions["registered_domain"].isin(original_domains)
].copy()

print("\n========== CLEAN DOMAIN EVALUATION ==========")
print("Original prediction rows:", len(predictions))
print("Original registered domains:", len(original_domains))
print("Clean rows:", len(clean))
print("Excluded rows:", len(predictions) - len(clean))
print("\nLabel distribution:")
print(clean["label"].value_counts())

if clean.empty or clean["label"].nunique() != 2:
    raise ValueError(
        "Clean subset is empty or does not contain both classes."
    )

y_true = clean["label"].to_numpy()
y_pred = clean["predicted_label"].to_numpy()
scores = clean["phishing_score"].to_numpy()

metrics = {
    "rows": len(clean),
    "registered_domains": clean["registered_domain"].nunique(),
    "accuracy": accuracy_score(y_true, y_pred),
    "phishing_precision": precision_score(
        y_true, y_pred, pos_label=0, zero_division=0
    ),
    "phishing_recall": recall_score(
        y_true, y_pred, pos_label=0, zero_division=0
    ),
    "phishing_f1": f1_score(
        y_true, y_pred, pos_label=0, zero_division=0
    ),
    "phishing_roc_auc": roc_auc_score(
        (y_true == 0).astype(int), scores
    ),
    "confusion_matrix_labels_0_phishing_1_legitimate":
        confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
}

print("\nMETRICS:")
for key, value in metrics.items():
    print(f"{key}: {value}")

clean.drop(
    columns=["registered_domain"]
).to_csv(
    RESULTS / "phiusiil_domain_disjoint_predictions.csv",
    index=False
)

pd.Series(metrics).to_json(
    RESULTS / "phiusiil_domain_disjoint_metrics.json",
    indent=2
)

print("\nClean-domain reports saved.")
