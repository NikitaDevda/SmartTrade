"""FYERS authentication and API client factory.

Usage (one-time per day, from project root):
    python -m smarttrade.data.fyers_client login

Usage in code:
    from smarttrade.data.fyers_client import get_fyers_client
    fyers = get_fyers_client()
"""
from __future__ import annotations

import json
import secrets
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fyers_apiv3 import fyersModel

from smarttrade.config import PROJECT_ROOT, load_settings
from smarttrade.logger import get_logger

log = get_logger(__name__)

# Already covered by .gitignore pattern "access_token*.json"
TOKEN_FILE: Path = PROJECT_ROOT / "access_token.json"
_STATE = "smarttrade"  # sent to FYERS and verified on return


class FyersAuthError(RuntimeError):
    """Raised for any authentication / token problem."""


# --------------------------------------------------------------------------
# Step 1: build the login session
# --------------------------------------------------------------------------
def _build_session() -> fyersModel.SessionModel:
    creds = load_settings().fyers
    if not creds.is_configured():
        raise FyersAuthError(
            "FYERS credentials missing. Fill FYERS_APP_ID, FYERS_SECRET_ID and "
            "FYERS_REDIRECT_URI in your .env file."
        )
    return fyersModel.SessionModel(
        client_id=creds.app_id,
        secret_key=creds.secret_id,
        redirect_uri=creds.redirect_uri,
        response_type="code",            # always "code"
        grant_type="authorization_code",  # always "authorization_code"
        state=_STATE,
    )


def get_login_url() -> str:
    """Return the FYERS login URL that the user opens in a browser."""
    return _build_session().generate_authcode()


# --------------------------------------------------------------------------
# Step 2: extract auth_code from the redirected URL
# --------------------------------------------------------------------------
def extract_auth_code(redirect_url: str) -> str:
    """Pull auth_code out of the URL FYERS redirected to.

    Also accepts a bare auth_code (no URL) for convenience.
    """
    text = redirect_url.strip()
    if "auth_code=" not in text:
        if text and "://" not in text and "=" not in text:
            return text  # user pasted only the code
        raise FyersAuthError("No auth_code found in the pasted text.")

    params = parse_qs(urlparse(text).query)
    if params.get("state", [_STATE])[0] != _STATE:
        raise FyersAuthError("State mismatch: possible tampered or stale URL.")
    code = params.get("auth_code", [""])[0]
    if not code:
        raise FyersAuthError("auth_code is empty in the redirect URL.")
    return code


# --------------------------------------------------------------------------
# Step 3: exchange auth_code for access_token
# --------------------------------------------------------------------------
def exchange_auth_code(auth_code: str) -> str:
    session = _build_session()
    session.set_token(auth_code)
    response = session.generate_token()
    if not isinstance(response, dict) or response.get("s") != "ok":
        # Log only the server message, never the secret or token
        msg = response.get("message") if isinstance(response, dict) else response
        raise FyersAuthError(f"Token generation failed: {msg}")
    return response["access_token"]


# --------------------------------------------------------------------------
# Token storage
# --------------------------------------------------------------------------
def save_token(access_token: str) -> None:
    payload = {
        "access_token": access_token,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    TOKEN_FILE.write_text(json.dumps(payload), encoding="utf-8")
    log.info("Access token saved to %s", TOKEN_FILE.name)


def load_token() -> str | None:
    if not TOKEN_FILE.exists():
        return None
    try:
        data = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        return data.get("access_token")
    except (json.JSONDecodeError, OSError):
        log.warning("Token file unreadable; ignoring it.")
        return None


# --------------------------------------------------------------------------
# Client factory (this is what the rest of the project uses)
# --------------------------------------------------------------------------
def _make_client(access_token: str) -> fyersModel.FyersModel:
    s = load_settings()
    return fyersModel.FyersModel(
        client_id=s.fyers.app_id,
        token=access_token,
        is_async=False,
        log_path=str(s.logs_dir),
    )


def get_fyers_client() -> fyersModel.FyersModel:
    """Return an authenticated FyersModel, or raise FyersAuthError.

    The token is validated against FYERS itself (get_profile) instead of
    guessing its expiry time.
    """
    token = load_token()
    if not token:
        raise FyersAuthError(
            "No saved token. Run: python -m smarttrade.data.fyers_client login"
        )
    client = _make_client(token)
    profile = client.get_profile()
    if not isinstance(profile, dict) or profile.get("s") != "ok":
        raise FyersAuthError(
            "Saved token is invalid or expired. "
            "Run: python -m smarttrade.data.fyers_client login"
        )
    return client


# --------------------------------------------------------------------------
# Interactive login (CLI)
# --------------------------------------------------------------------------
def interactive_login() -> None:
    url = get_login_url()
    print("\n1) Browser mein FYERS login page khulega (agar nahi khula to ye URL copy karo):\n")
    print(url, "\n")
    webbrowser.open(url, new=1)
    print("2) Login ke baad browser 'site can't be reached' dikha sakta hai. Ye NORMAL hai.")
    print("3) Address bar ka POORA URL copy karke yahan paste karo.\n")
    pasted = input("Redirected URL: ")

    code = extract_auth_code(pasted)
    token = exchange_auth_code(code)
    save_token(token)

    client = _make_client(token)
    profile = client.get_profile()
    if profile.get("s") == "ok":
        name = profile.get("data", {}).get("name", "unknown")
        print(f"\nLogin successful. Connected as: {name}")
    else:
        raise FyersAuthError(f"Token saved but profile check failed: {profile.get('message')}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if cmd == "login":
            interactive_login()
        elif cmd == "check":
            c = get_fyers_client()
            print("Token is valid. Profile status:", c.get_profile().get("s"))
        else:
            print("Usage:\n  python -m smarttrade.data.fyers_client login\n  python -m smarttrade.data.fyers_client check")
    except FyersAuthError as exc:
        log.error("%s", exc)
        sys.exit(1)