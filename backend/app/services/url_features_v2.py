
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

DOWNLOAD_EXTENSIONS = {
    "zip", "rar", "7z", "tar", "gz",
    "pdf", "doc", "docx", "xls", "xlsx",
    "apk", "dmg", "iso",
}

EXECUTABLE_EXTENSIONS = {
    "exe", "msi", "bat", "cmd", "com",
    "scr", "vbs", "ps1", "sh", "jar",
    "dll", "bin",
}

DOWNLOAD_KEYWORDS = {
    "download",
    "attachment",
    "installer",
    "setup",
    "file",
}

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)

EXPLICIT_SCHEME_PATTERN = re.compile(
    r"^[a-zA-Z][a-zA-Z0-9+.-]*://"
)

PATH_TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9]+"
)


def extract_url_features_v2(url: str) -> dict:
    """
    Extract V2 numerical features from a URL.

    This function does not visit or connect to the URL.

    URLs without an explicit scheme are parsed without
    assuming that they use HTTPS.
    """

    if not isinstance(url, str):
        raise ValueError("URL must be a string.")

    url = url.strip()

    if not url:
        raise ValueError("URL must be a non-empty string.")

    if any(char.isspace() for char in url):
        raise ValueError("URL must not contain whitespace.")

    scheme_match = EXPLICIT_SCHEME_PATTERN.match(url)

    if scheme_match:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()

        if scheme not in ("http", "https"):
            raise ValueError(
                "Enter a valid HTTP or HTTPS URL."
            )

    else:
        parsed = urlsplit("//" + url)
        scheme = "missing"

    try:
        hostname = parsed.hostname

        # Accessing port also validates malformed port values.
        _ = parsed.port

    except ValueError as error:
        raise ValueError("Invalid URL format.") from error

    if not hostname:
        raise ValueError("URL must contain a hostname.")

    hostname = hostname.lower()
    full_url = url.lower()
    path = parsed.path.lower()

    # Detect IP addresses and count subdomains.
    try:
        ipaddress.ip_address(hostname)

        has_ip_address = 1
        subdomain_count = 0

    except ValueError:
        has_ip_address = 0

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

    # Suspicious keyword heuristic.
    has_suspicious_keyword = int(
        any(
            keyword in full_url
            for keyword in SUSPICIOUS_KEYWORDS
        )
    )

    # Count non-empty path segments.
    path_segments = [
        segment
        for segment in path.split("/")
        if segment
    ]

    path_segment_count = len(path_segments)

    # Count alphanumeric path tokens.
    path_tokens = PATH_TOKEN_PATTERN.findall(path)

    path_token_count = len(path_tokens)

    # Inspect the extension of the final path segment.
    final_segment = path_segments[-1] if path_segments else ""

    extension = ""

    if "." in final_segment:
        extension = final_segment.rsplit(".", 1)[-1]

    has_download_extension = int(
        extension in DOWNLOAD_EXTENSIONS
    )

    has_executable_extension = int(
        extension in EXECUTABLE_EXTENSIONS
    )

    # Match download-related keywords as complete tokens.
    has_download_keyword = int(
        any(
            token in DOWNLOAD_KEYWORDS
            for token in path_tokens
        )
    )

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

        "has_ip_address": has_ip_address,

        "has_suspicious_keyword": has_suspicious_keyword,

        "scheme_missing": int(scheme == "missing"),

        "scheme_http": int(scheme == "http"),

        "scheme_https": int(scheme == "https"),

        "path_segment_count": path_segment_count,

        "path_token_count": path_token_count,

        "has_download_extension": has_download_extension,

        "has_executable_extension": has_executable_extension,

        "has_download_keyword": has_download_keyword,
    }

    return features
