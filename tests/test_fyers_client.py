import pytest

from smarttrade.data.fyers_client import FyersAuthError, extract_auth_code


def test_extract_code_from_full_url():
    url = "http://127.0.0.1:5000/?s=ok&code=200&auth_code=ABC123&state=smarttrade"
    assert extract_auth_code(url) == "ABC123"


def test_extract_code_accepts_bare_code():
    assert extract_auth_code("  ABC123  ") == "ABC123"


def test_state_mismatch_is_rejected():
    url = "http://127.0.0.1:5000/?auth_code=ABC123&state=evil"
    with pytest.raises(FyersAuthError):
        extract_auth_code(url)


def test_missing_code_is_rejected():
    with pytest.raises(FyersAuthError):
        extract_auth_code("http://127.0.0.1:5000/?s=error&code=500&state=smarttrade")


def test_empty_code_is_rejected():
    with pytest.raises(FyersAuthError):
        extract_auth_code("http://127.0.0.1:5000/?auth_code=&state=smarttrade")