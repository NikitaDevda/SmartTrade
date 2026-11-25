"""Central configuration loader for SmartTrade AI."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

# smarttrade/config.py -> parents[0]=smarttrade, parents[1]=project root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Load .env into os.environ (silently does nothing if file is missing)
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class FyersCredentials:
    app_id: str
    secret_id: str
    redirect_uri: str

    def is_configured(self) -> bool:
        """True only if all values are real (not empty / not placeholder)."""
        values = [self.app_id, self.secret_id, self.redirect_uri]
        placeholders = {"", "XXXXXXXXXX-100", "your_secret_here"}
        return all(v and v not in placeholders for v in values)


@dataclass(frozen=True)
class Settings:
    random_seed: int
    symbols: list[str]
    timeframes: list[str]
    start_date: str
    end_date: str
    start_dates: dict[str, str]
    raw_dir: Path
    processed_dir: Path
    features_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    logs_dir: Path
    initial_capital: float
    risk_per_trade_pct: float
    stop_loss_pct: float
    take_profit_pct: float
    fyers: FyersCredentials


def _resolve(path_str: str) -> Path:
    """Turn a relative path from YAML into an absolute path under project root."""
    return (PROJECT_ROOT / path_str).resolve()


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Read settings.yaml + env vars once and cache the result."""
    yaml_path = PROJECT_ROOT / "config" / "settings.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing config file: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    settings = Settings(
        random_seed=int(cfg["project"]["random_seed"]),
        symbols=list(cfg["data"]["symbols"]),
        timeframes=[str(t) for t in cfg["data"]["timeframes"]],
        start_date=str(cfg["data"]["start_date"]),
        end_date=str(cfg["data"]["end_date"]),
        start_dates={str(k): str(v) for k, v in cfg["data"].get("start_dates", {}).items()},
        raw_dir=_resolve(paths["raw"]),
        processed_dir=_resolve(paths["processed"]),
        features_dir=_resolve(paths["features"]),
        artifacts_dir=_resolve(paths["artifacts"]),
        reports_dir=_resolve(paths["reports"]),
        logs_dir=_resolve(paths["logs"]),
        initial_capital=float(cfg["trading"]["initial_capital"]),
        risk_per_trade_pct=float(cfg["trading"]["risk_per_trade_pct"]),
        stop_loss_pct=float(cfg["trading"]["stop_loss_pct"]),
        take_profit_pct=float(cfg["trading"]["take_profit_pct"]),
        fyers=FyersCredentials(
            app_id=os.getenv("FYERS_APP_ID", ""),
            secret_id=os.getenv("FYERS_SECRET_ID", ""),
            redirect_uri=os.getenv("FYERS_REDIRECT_URI", ""),
        ),
    )

    # Make sure output directories exist
    for d in (
        settings.raw_dir, settings.processed_dir, settings.features_dir,
        settings.artifacts_dir, settings.reports_dir, settings.logs_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    return settings