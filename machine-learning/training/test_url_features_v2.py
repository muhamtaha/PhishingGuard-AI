from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from backend.app.services.url_features_v2 import (
    extract_url_features_v2
)

test_urls = [
    "https://example.com",
    "http://example.com/login",
    "example.com/download/setup.exe",
    "example.com/documents/report.pdf",
    "https://192.168.1.1/admin",
    "https://[2001:db8::1]/admin",
    "https://example.com/files/REPORT.EXE?version=2",
    "example.com/archive.tar.gz",
    "example.com/download/",
    "https://example.com/path/file.zip#section",
]

expected_feature_count = 21

print("V2 EDGE CASE TESTS")
print("=" * 45)

for url in test_urls:
    features = extract_url_features_v2(url)

    assert len(features) == expected_feature_count
    assert all(isinstance(value, int) for value in features.values())

    scheme_total = (
        features["scheme_missing"]
        + features["scheme_http"]
        + features["scheme_https"]
    )

    assert scheme_total == 1

    print("\nPASS:", url)
    print("Feature count:", len(features))
    print("Scheme indicators:", scheme_total)
    print("IP address:", features["has_ip_address"])
    print("Download extension:", features["has_download_extension"])
    print("Executable extension:", features["has_executable_extension"])


invalid_urls = [
    "",
    "example.com bad",
    "ftp://example.com",
    "https://",
]

print("\nINVALID URL TESTS")
print("=" * 45)

for url in invalid_urls:
    try:
        extract_url_features_v2(url)
    except ValueError:
        print("PASS: Rejected:", repr(url))
    else:
        raise AssertionError(
            f"Invalid URL was accepted: {url!r}"
        )

print("\nALL TESTS PASSED")
