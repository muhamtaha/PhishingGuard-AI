
import pandas as pd
import tldextract
import ipaddress
from urllib.parse import urlsplit
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "machine-learning"
    / "datasets"
    / "cleaned_dataset.csv"
)

df = pd.read_csv(DATASET_FILE)

extract = tldextract.TLDExtract()

def inspect_url(url):
    try:
        value = str(url).strip()

        if "://" not in value:
            value = "https://" + value

        hostname = urlsplit(value).hostname

        if not hostname:
            return None, "Missing hostname"

        try:
            ipaddress.ip_address(hostname)
            return hostname, "IP address"
        except ValueError:
            pass

        result = extract(hostname)

        if not result.top_domain_under_public_suffix:
            return hostname, "No recognized registered domain"

        return hostname, "Registered domain"

    except (ValueError, TypeError):
        return None, "Invalid URL"


df[["Hostname", "HostType"]] = df["URL"].apply(
    lambda url: pd.Series(inspect_url(url))
)

unknown = df[
    df["HostType"] == "No recognized registered domain"
]

print("Unclassified URL count:", len(unknown))
print("\nUnclassified records:\n")

for _, row in unknown.iterrows():
    print(
        "Label:", row["ClassLabel"],
        "| URL:", row["URL"],
        "| Hostname:", row["Hostname"]
    )
