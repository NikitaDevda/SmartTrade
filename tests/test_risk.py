from smarttrade.strategy.risk_management import *

def test_size_never_exceeds_cap_or_cash():
    cfg = RiskConfig()
    n = position_size(100000, 5000, 100, 1, cfg)
    assert n * 100 <= 5000

def test_stop_before_target_same_day():
    assert check_exit(100, 110, 90, stop=95, target=105)[0] == "stop_loss"

def test_gap_down_exits_at_open():
    assert check_exit(90, 92, 88, stop=95, target=105) == ("stop_loss_gap", 90)