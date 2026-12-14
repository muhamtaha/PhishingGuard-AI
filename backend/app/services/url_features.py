
from urllib.parse import urlsplit
import ipaddress
import re
import tldextract


SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "update",
    "account",
    "password",
    "confirm",
    "signin",
    "banking",
    "suspend",
]


# Use the Public Suffix List to identify registered domains.
# Disable automatic network fetching for reproducibility.
extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)


def extract_url_features(url: str) -> dict:
    """
    Extract 14 numerical features from a URL.

    This function does not visit or connect to the URL.

    URLs without an explicit scheme are assigned HTTPS.
    URLs containing whitespace or invalid schemes are rejected.
    """

    # Validate input type.
    if not isinstance(url, str):
        raise ValueError("URL must be a string.")

    # Remove leading and trailing whitespace.
    url = url.strip()

    if not url:
        raise ValueError("URL must be a non-empty string.")

    # Reject internal whitespace.
    if any(char.isspace() for char in url):
        raise ValueError("URL must not contain whitespace.")

    # Add default HTTPS scheme when missing.
    if "://" not in url:
        url = "https://" + url

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname

    except ValueError as error:
        raise ValueError("Invalid URL format.") from error

    # Validate scheme and hostname.
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(
            "Enter a valid HTTP or HTTPS URL."
        )

    if not hostname:
        raise ValueError("URL must contain a hostname.")

    hostname = hostname.lower()
    full_url = url.lower()

    # Detect IPv4 and IPv6 addresses.
    try:
        ipaddress.ip_address(hostname)

        has_ip_address = 1
        subdomain_count = 0

    except ValueError:
        has_ip_address = 0

        # Extract registered domain information.
        domain_info = extract_domain(hostname)

        if domain_info.top_domain_under_public_suffix:
            subdomain_count = (
                len(domain_info.subdomain.split("."))
                if domain_info.subdomain
                else 0
            )
        else:
            subdomain_count = 0

    # Count query parameters.
    query_parameter_count = (
        len([
            item
            for item in parsed.query.split("&")
            if item
        ])
        if parsed.query
        else 0
    )

    # Detect suspicious keywords in the complete URL.
    has_suspicious_keyword = int(
        any(
            keyword in full_url
            for keyword in SUSPICIOUS_KEYWORDS
        )
    )

    # Extract numerical features.
    features = {
        "url_length": len(url),

        "hostname_length": len(hostname),

        "path_length": len(parsed.path),

        "query_length": len(parsed.query),

        "num_dots": hostname.count("."),

        "num_subdomains": subdomain_count,

        "num_hyphens": hostname.count("-"),

        "num_at_symbols": url.count("@"),

        "num_digits": sum(
            char.isdigit()
            for char in url
        ),

        "num_special_chars": len(
            re.findall(r"[^a-zA-Z0-9]", url)
        ),

        "query_parameter_count": query_parameter_count,

        "uses_https": int(
            parsed.scheme.lower() == "https"
        ),

        "has_ip_address": has_ip_address,

        "has_suspicious_keyword": has_suspicious_keyword,
    }

    return features
