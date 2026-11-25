"""Backtest engine ke tests (hand-calculated expected values). Run: pytest tests/test_backtest.py -v"""
import numpy as np
import pandas as pd
import pytest

from smarttrade.backtest.backtest import (
    BacktestConfig,
    performance_metrics,
    run_backtest,
    trade_metrics,
)
from smarttrade.strategy.signal_generator import BUY, HOLD, SELL

DATES = pd.bdate_range("2024-01-01", periods=8, name="date")
OPEN = np.arange(100.0, 108.0)  # 100, 101, ..., 107
CLOSE = OPEN + 0.5
ZERO_COST = BacktestConfig(
    initial_capital=10_000, position_pct=1.0, max_positions=1, cost_bps=0, slippage_bps=0
)


def _market(symbols=("A",)):
    opens = pd.DataFrame({s: OPEN for s in symbols}, index=DATES)
    closes = pd.DataFrame({s: CLOSE for s in symbols}, index=DATES)
    return opens, closes


def _signals(rows):
    """rows: [(date_index, symbol, signal, proba), ...]"""
    return pd.DataFrame(
        {
            "symbol": [r[1] for r in rows],
            "signal": [r[2] for r in rows],
            "proba": [r[3] for r in rows],
        },
        index=pd.DatetimeIndex([DATES[r[0]] for r in rows], name="date"),
    )


# ------------------------- ENGINE -------------------------
def test_no_trades_keeps_capital_constant():
    opens, closes = _market()
    eq, trades = run_backtest(_signals([(0, "A", HOLD, 0.5)]), opens, closes, ZERO_COST)
    assert trades.empty
    assert np.allclose(eq["equity"], 10_000)


def test_entry_executes_next_day_open_not_signal_day():
    opens, closes = _market()
    eq, trades = run_backtest(_signals([(0, "A", BUY, 0.9)]), opens, closes, ZERO_COST)
    t = trades.iloc[0]
    assert t["entry_date"] == DATES[1]  # signal din 0 ka, trade din 1 ka
    assert t["entry_price"] == 101.0    # din 1 ka OPEN
    assert t["shares"] == 99            # floor(10000 / 101)
    assert t["exit_reason"] == "end_of_backtest"
    # cash 1 + 99 * 107.5 (aakhri close)
    assert eq["equity"].iloc[-1] == pytest.approx(10_643.5)


def test_sell_signal_exits_at_next_open():
    opens, closes = _market()
    sig = _signals([(0, "A", BUY, 0.9), (3, "A", SELL, 0.1)])
    eq, trades = run_backtest(sig, opens, closes, ZERO_COST)
    t = trades.iloc[0]
    assert t["exit_reason"] == "sell_signal"
    assert t["exit_date"] == DATES[4]
    assert t["exit_price"] == 104.0
    assert t["pnl"] == pytest.approx(99 * (104.0 - 101.0))
    assert eq["equity"].iloc[-1] == pytest.approx(10_297.0)  # 1 + 99 * 104


def test_costs_and_slippage_reduce_final_equity():
    opens, closes = _market()
    cfg = BacktestConfig(
        initial_capital=10_000, position_pct=1.0, max_positions=1, cost_bps=10, slippage_bps=5
    )
    eq, trades = run_backtest(_signals([(0, "A", BUY, 0.9)]), opens, closes, cfg)
    assert eq["equity"].iloc[-1] < 10_643.5
    assert trades["fees"].iloc[0] > 0


def test_max_positions_picks_highest_probability_and_cash_never_negative():
    opens, closes = _market(("A", "B"))
    sig = _signals([(0, "A", BUY, 0.6), (0, "B", BUY, 0.7)])
    eq, trades = run_backtest(sig, opens, closes, ZERO_COST)  # max_positions=1
    assert len(trades) == 1
    assert trades.iloc[0]["symbol"] == "B"
    assert (eq["cash"] >= 0).all()


def test_signal_on_last_day_is_ignored():
    opens, closes = _market()
    sig = _signals([(0, "A", HOLD, 0.5), (7, "A", BUY, 0.9)])
    _, trades = run_backtest(sig, opens, closes, ZERO_COST)
    assert trades.empty  # agle din ka open hai hi nahi


def test_future_prices_do_not_change_past_equity():
    """No look-ahead: din 6-7 ke prices badlo, din 0-5 ki equity bilkul same rehni chahiye."""
    opens, closes = _market()
    sig = _signals([(0, "A", BUY, 0.9)])
    eq1, _ = run_backtest(sig, opens, closes, ZERO_COST)

    opens2, closes2 = opens.copy(), closes.copy()
    opens2.iloc[6:] *= 0.5
    closes2.iloc[6:] *= 0.5
    eq2, _ = run_backtest(sig, opens2, closes2, ZERO_COST)

    assert np.allclose(eq1["equity"].iloc[:6], eq2["equity"].iloc[:6])
    assert not np.isclose(eq1["equity"].iloc[-1], eq2["equity"].iloc[-1])


def test_config_validation():
    with pytest.raises(ValueError):
        BacktestConfig(position_pct=0)
    with pytest.raises(ValueError):
        BacktestConfig(max_positions=0)


# ------------------------- METRICS -------------------------
def test_max_drawdown_and_duration():
    eq = pd.Series([100, 120, 90, 110, 125.0])
    m = performance_metrics(eq, BacktestConfig())
    assert m["max_drawdown_pct"] == pytest.approx(-25.0)  # 120 -> 90
    assert m["max_dd_duration_days"] == 2                 # 90 aur 110 dono 120 ke neeche


def test_sharpe_matches_formula():
    rets = np.array([0.01, -0.01, 0.02, 0.0, 0.015, -0.005])
    eq = pd.Series(100 * np.concatenate([[1.0], np.cumprod(1 + rets)]))
    m = performance_metrics(eq, BacktestConfig(risk_free_rate=0.0))
    assert m["sharpe"] == pytest.approx(rets.mean() / rets.std(ddof=1) * np.sqrt(252))


def test_cagr_over_exactly_one_year():
    eq = pd.Series(np.linspace(100, 110, 253))  # 252 returns = 1 saal
    m = performance_metrics(eq, BacktestConfig())
    assert m["total_return_pct"] == pytest.approx(10.0)
    assert m["cagr_pct"] == pytest.approx(10.0)


def test_trade_metrics():
    trades = pd.DataFrame(
        {
            "pnl": [10.0, -5.0, 20.0, -1.0],
            "return_pct": [1.0, -0.5, 2.0, -0.1],
            "holding_days": [2, 3, 4, 1],
            "fees": [0.1, 0.1, 0.1, 0.1],
        }
    )
    m = trade_metrics(trades)
    assert m["n_trades"] == 4
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["profit_factor"] == pytest.approx(5.0)  # 30 / 6