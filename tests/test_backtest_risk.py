import pandas as pd
import pytest
from smarttrade.backtest import backtest as bt


def make(low2=99.0, high2=101.0, open2=100.0):
    idx = pd.bdate_range("2026-01-05", periods=5)
    opens = pd.DataFrame({"A": 100.0}, index=idx)
    highs = pd.DataFrame({"A": 101.0}, index=idx)
    lows = pd.DataFrame({"A": 99.0}, index=idx)
    closes = pd.DataFrame({"A": 100.0}, index=idx)
    atrs = pd.DataFrame({"A": 2.0}, index=idx)
    opens.iloc[2, 0], highs.iloc[2, 0], lows.iloc[2, 0] = open2, high2, low2
    sig = pd.DataFrame({"symbol": ["A"], "signal": [bt.BUY], "proba": [0.9]}, index=[idx[0]])
    cfg = bt.BacktestConfig(use_risk=True, cost_bps=0, slippage_bps=0, position_pct=0.5,
                            max_positions=1, risk_per_trade=0.01, atr_stop_mult=2.0, reward_risk=2.0)
    return sig, opens, highs, lows, closes, atrs, cfg


def run(**kw):
    sig, o, h, l, c, a, cfg = make(**kw)
    _, trades = bt.run_backtest(sig, o, c, cfg, highs=h, lows=l, atrs=a)
    return trades.iloc[0]


def test_stop_loss_fills_at_stop():
    t = run(low2=95.0)                      # stop = 100 - 2*2 = 96
    assert t["exit_reason"] == "stop_loss" and t["exit_price"] == pytest.approx(96.0)


def test_take_profit_fills_at_target():
    t = run(high2=109.0)                    # target = 100 + 2*4 = 108
    assert t["exit_reason"] == "take_profit" and t["exit_price"] == pytest.approx(108.0)


def test_gap_down_fills_at_open_not_stop():
    t = run(open2=90.0, high2=92.0, low2=88.0)
    assert t["exit_reason"] == "stop_loss_gap" and t["exit_price"] == pytest.approx(90.0)


def test_stop_wins_when_both_hit_same_day():
    t = run(high2=109.0, low2=95.0)
    assert t["exit_reason"] == "stop_loss"


def test_risk_sizing_respects_one_percent_risk():
    t = run(low2=95.0)                      # risk/share = 4, 1% of 100000 = 1000 -> 250 shares
    assert t["shares"] == 250
    assert t["pnl"] == pytest.approx(-1000.0)   # 250 * (96 - 100)


def test_use_risk_requires_ohlc():
    sig, o, h, l, c, a, cfg = make()
    with pytest.raises(ValueError):
        bt.run_backtest(sig, o, c, cfg)