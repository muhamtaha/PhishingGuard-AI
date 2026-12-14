
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "phiusiil_raw.csv"
)


def main():

    print("Downloading PhiUSIIL dataset from UCI...")

    dataset = fetch_ucirepo(id=967)

    features = dataset.data.features
    targets = dataset.data.targets

    df = pd.concat(
        [features, targets],
        axis=1,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDownload completed successfully!")

    print("Dataset shape:", df.shape)

    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head().to_string())

    print("\nSaved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
