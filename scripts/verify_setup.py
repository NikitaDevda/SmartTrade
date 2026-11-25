"""Run this after setup to verify that everything is installed and configured."""
from __future__ import annotations

import importlib
import sys

REQUIRED = [
    "pandas", "numpy", "pyarrow", "yaml", "dotenv", "requests",
    "fyers_apiv3", "sklearn", "xgboost", "shap", "joblib",
    "matplotlib", "plotly", "streamlit", "pytest",
]


def check_imports() -> bool:
    ok = True
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "n/a")
            print(f"[OK]   {name:<14} {version}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"[FAIL] {name:<14} {exc}")
    return ok


def check_config() -> bool:
    from smarttrade.config import load_settings
    from smarttrade.logger import get_logger

    s = load_settings()
    log = get_logger("verify_setup")
    log.info("Project settings loaded successfully")
    print(f"[OK]   symbols       {len(s.symbols)} configured")
    print(f"[OK]   raw data dir  {s.raw_dir}")
    if s.fyers.is_configured():
        print("[OK]   FYERS creds   configured")
    else:
        print("[INFO] FYERS creds   not set yet (this is expected before Phase 2)")
    return True


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}\n")
    imports_ok = check_imports()
    config_ok = check_config()
    print("\nSETUP", "COMPLETE ✅" if imports_ok and config_ok else "HAS ISSUES ❌")
    sys.exit(0 if imports_ok and config_ok else 1)