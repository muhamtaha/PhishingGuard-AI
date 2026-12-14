
from pathlib import Path

import joblib
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "training_dataset.csv"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "models"
    / "random_forest_model.joblib"
)


def main():
    print("Loading dataset and trained model...")

    df = pd.read_csv(DATASET_FILE)
    model = joblib.load(MODEL_FILE)

    X = df.drop(columns=["ClassLabel"])
    y = df["ClassLabel"]

    groups = pd.util.hash_pandas_object(X, index=False)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]

    print("Test records:", len(X_test))
    print("\nCalculating permutation importance...")

    phishing_f1 = make_scorer(
        f1_score,
        pos_label=0,
    )

    results = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=phishing_f1,
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Mean Importance": results.importances_mean,
        "Std Deviation": results.importances_std,
    })

    importance = importance.sort_values(
        "Mean Importance",
        ascending=False,
    )

    print("\nPERMUTATION IMPORTANCE:")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
