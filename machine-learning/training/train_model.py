
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "machine-learning" / "models"
MODEL_FILE = MODEL_DIR / "random_forest_model.joblib"


def main():
    print("Loading training dataset...")

    df = pd.read_csv(DATASET_FILE)

    X = df.drop(columns=["ClassLabel"])
    y = df["ClassLabel"]

    print("Dataset shape:", df.shape)
    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    print("\nPreparing group-aware train/test split...")

    groups = pd.util.hash_pandas_object(X, index=False)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, pos_label=0))
    print("Recall:", recall_score(y_test, predictions, pos_label=0))
    print("F1 Score:", f1_score(y_test, predictions, pos_label=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Phishing", "Legitimate"],
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully:")
    print(MODEL_FILE)


if __name__ == "__main__":
    main()
