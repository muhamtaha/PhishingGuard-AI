
from pathlib import Path
import sys

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.url_features import extract_url_features


# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

DATASET_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "largest_collision_urls.csv"
)


# --------------------------------------------------
# 3. TARGET FEATURE COMBINATION
# --------------------------------------------------

TARGET_FEATURES = {
    "url_length": 29,
    "hostname_length": 21,
    "path_length": 0,
    "query_length": 0,
    "num_dots": 2,
    "num_subdomains": 1,
    "num_hyphens": 1,
    "num_at_symbols": 0,
    "num_digits": 0,
    "num_special_chars": 6,
    "query_parameter_count": 0,
    "uses_https": 1,
    "has_ip_address": 0,
    "has_suspicious_keyword": 0,
}


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Loading original dataset...")

    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found: {DATASET_PATH}")
        return

    df = pd.read_csv(DATASET_PATH)

    print(f"Original dataset rows: {len(df)}")

    if "URL" not in df.columns or "ClassLabel" not in df.columns:
        print("ERROR: Required columns URL and ClassLabel are missing.")
        return

    matching_records = []
    rejected_records = []

    feature_names = list(TARGET_FEATURES.keys())

    print("\nInspecting URLs...")
    print("Please wait...\n")

    # --------------------------------------------------
    # 5. EXTRACT AND COMPARE FEATURES
    # --------------------------------------------------

    for index, row in df.iterrows():

        url = row["URL"]
        label = row["ClassLabel"]

        try:

            features = extract_url_features(url)

            if features is None:
                continue

            # Compare all 14 extracted features
            if all(
                features.get(feature) == TARGET_FEATURES[feature]
                for feature in feature_names
            ):

                matching_records.append({
                    "row_index": index,
                    "URL": url,
                    "ClassLabel": label,
                    **{
                        feature: features.get(feature)
                        for feature in feature_names
                    }
                })

        except (ValueError, TypeError, KeyError) as error:

            rejected_records.append({
                "row_index": index,
                "URL": url,
                "ClassLabel": label,
                "rejection_reason": str(error)
            })

        if (index + 1) % 10000 == 0:
            print(f"Processed {index + 1} rows...")

    # --------------------------------------------------
    # 6. SAVE MATCHING RECORDS
    # --------------------------------------------------

    results_df = pd.DataFrame(matching_records)

    results_df.to_csv(OUTPUT_PATH, index=False)

    # --------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("LARGEST FEATURE COLLISION ANALYSIS")
    print("=" * 55)

    print(f"Total original rows: {len(df)}")
    print(f"Matching URLs: {len(results_df)}")
    print(f"Rejected during extraction: {len(rejected_records)}")

    if not results_df.empty:

        print("\nLabel distribution:")

        print(
            results_df["ClassLabel"]
            .value_counts()
            .sort_index()
        )

        print("\nMatching URLs:")

        for _, record in results_df.iterrows():

            print(
                f"\nURL: {record['URL']}"
                f"\nLabel: {record['ClassLabel']}"
            )

    else:

        print("\nNo matching URLs found.")

    print("\nResults saved to:")
    print(OUTPUT_PATH)

    # --------------------------------------------------
    # 8. SAVE REJECTED RECORDS IF ANY
    # --------------------------------------------------

    if rejected_records:

        rejected_df = pd.DataFrame(rejected_records)

        rejected_path = (
            PROJECT_ROOT
            / "machine-learning"
            / "datasets"
            / "largest_collision_rejected.csv"
        )

        rejected_df.to_csv(rejected_path, index=False)

        print("\nRejected records saved to:")
        print(rejected_path)


# --------------------------------------------------
# 9. RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":
    main()
