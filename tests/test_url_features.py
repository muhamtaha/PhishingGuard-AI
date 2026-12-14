
import pytest

from backend.app.services.url_features import extract_url_features


def test_basic_url():
    result = extract_url_features("https://example.com")

    assert result["hostname_length"] == 11
    assert result["uses_https"] == 1
    assert result["has_ip_address"] == 0


def test_suspicious_keyword_detection():
    result = extract_url_features("https://example.com/login")

    assert result["has_suspicious_keyword"] == 1


def test_url_without_scheme():
    result = extract_url_features("example.com")

    assert result["uses_https"] == 1
    assert result["hostname_length"] == 11


def test_ip_address_detection():
    result = extract_url_features("http://192.0.2.1/login")

    assert result["has_ip_address"] == 1


def test_subdomain_count():
    result = extract_url_features("https://mail.example.com")

    assert result["num_subdomains"] == 1


def test_empty_url():
    with pytest.raises(ValueError):
        extract_url_features("")


def test_invalid_scheme():
    with pytest.raises(ValueError):
        extract_url_features("ftp://example.com")


def test_whitespace_url():
    with pytest.raises(ValueError):
        extract_url_features("https://example .com")
