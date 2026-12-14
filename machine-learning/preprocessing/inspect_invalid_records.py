
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "machine-learning" / "datasets" / "cleaned_dataset.csv"


def inspect_url(value):
    url = str(value).strip()

    if any(char.isspace() for char in url):
        return "contains_whitespace"

    if "://" not in url:
        url = "https://" + url

    try:
        parsed = urlsplit(url)

        if parsed.scheme not in ("http", "https"):
            return "invalid_scheme"

        if not parsed.hostname:
            return "missing_hostname"

        return "valid_structure"

    except ValueError:
        return "parse_error"


def main():
    df = pd.read_csv(DATASET)

    bad = df[df["subdomain_count"] < 0].copy()
    bad["url_status"] = bad["URL"].apply(inspect_url)

    print("URL STRUCTURE RESULTS:")
    print(bad["url_status"].value_counts().to_string())

    print("\nINVALID OR UNUSUAL EXAMPLES:")
    print(
        bad[bad["url_status"] != "valid_structure"]
        [["URL", "url_status", "ClassLabel"]]
        .head(15)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
