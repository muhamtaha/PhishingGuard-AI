
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "largest_collision_urls.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "domain_collision_analysis.csv"
)


def main():

    print("Loading collision records...")

    df = pd.read_csv(INPUT_PATH)

    # Extract hostname-like text from URL
    df["domain"] = (
        df["URL"]
        .astype(str)
        .str.replace(r"^https?://", "", regex=True)
        .str.split("/")
        .str[0]
        .str.split(":")
        .str[0]
        .str.lower()
    )

    # Remove www prefix for a basic comparison
    df["domain_without_www"] = (
        df["domain"]
        .str.replace(r"^www\.", "", regex=True)
    )

    # Extract final domain suffix
    df["tld"] = (
        df["domain_without_www"]
        .str.rsplit(".", n=1)
        .str[-1]
    )

    print("\nTotal records:", len(df))
    print("Unique domains:", df["domain"].nunique())
    print(
        "Unique domains without www:",
        df["domain_without_www"].nunique()
    )

    print("\nLabel distribution:")
    print(df["ClassLabel"].value_counts().sort_index())

    print("\nTLD distribution:")
    print(df["tld"].value_counts().head(20))

    print("\nDomains by label:")
    print(
        df.groupby("ClassLabel")["domain_without_www"]
        .nunique()
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nAnalysis saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
