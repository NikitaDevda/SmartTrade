from pathlib import Path

from smarttrade.config import PROJECT_ROOT, load_settings


def test_project_root_has_config_folder():
    assert (PROJECT_ROOT / "config" / "settings.yaml").exists()


def test_settings_load_and_types():
    s = load_settings()
    assert isinstance(s.symbols, list) and len(s.symbols) > 0
    assert all(sym.startswith("NSE:") for sym in s.symbols)
    assert s.initial_capital > 0
    assert isinstance(s.raw_dir, Path)


def test_output_directories_are_created():
    s = load_settings()
    for d in (s.raw_dir, s.processed_dir, s.features_dir, s.artifacts_dir):
        assert d.exists() and d.is_dir()


def test_settings_are_cached():
    assert load_settings() is load_settings()