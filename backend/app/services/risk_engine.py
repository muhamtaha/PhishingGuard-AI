
from pathlib import Path

import joblib
import pandas as pd

from backend.app.services.url_features_v2 import extract_url_features_v2


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "models"
    / "random_forest_features_v2.joblib"
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"V2 model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not contain feature names."
        )

    expected_features = list(model.feature_names_in_)

    if len(expected_features) != 21:
        raise ValueError(
            f"Expected 21 model features, got {len(expected_features)}."
        )

    return model, expected_features


model, FEATURE_NAMES = load_model()


def analyze_url_with_model(url: str) -> dict:
    features = extract_url_features_v2(url)

    feature_data = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    prediction = int(model.predict(feature_data)[0])

    probabilities = model.predict_proba(feature_data)[0]

    class_probabilities = {
        int(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    phishing_probability = class_probabilities.get(0, 0.0)

    if prediction == 0:
        result = "likely_phishing"
    else:
        result = "likely_legitimate"

    return {
        "prediction": prediction,
        "result": result,
        "phishing_probability": round(
            phishing_probability, 4
        ),
        "features": features
    }
