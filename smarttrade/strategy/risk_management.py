from dataclasses import dataclass
import math


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.01      # har trade mein equity ka max 1% risk
    atr_stop_mult: float = 2.0        # stop = entry - 2*ATR
    reward_risk: float = 2.0          # take profit = 2x risk
    max_position_pct: float = 0.20    # ek stock mein max 20% equity
    max_positions: int = 5

    def __post_init__(self):
        assert 0 < self.risk_per_trade < 0.1
        assert self.atr_stop_mult > 0 and self.reward_risk > 0
        assert 0 < self.max_position_pct <= 1


def stop_and_target(entry: float, atr: float, cfg: RiskConfig):
    risk = cfg.atr_stop_mult * atr
    stop = entry - risk
    target = entry + cfg.reward_risk * risk
    return stop, target


def position_size(equity: float, cash: float, entry: float, atr: float, cfg: RiskConfig) -> int:
    """Fixed-fractional sizing: shares = (equity * risk%) / risk per share."""
    risk_per_share = cfg.atr_stop_mult * atr
    if risk_per_share <= 0 or entry <= 0:
        return 0
    by_risk = (equity * cfg.risk_per_trade) / risk_per_share
    by_cap = (equity * cfg.max_position_pct) / entry
    by_cash = cash / entry
    return max(0, math.floor(min(by_risk, by_cap, by_cash)))


def check_exit(day_open, day_high, day_low, stop, target):
    """Long position ka exit. Returns (reason, price) ya None.
    Gap handle hota hai, aur dono ek hi din hit hon to stop pehle maana jata hai (conservative)."""
    if day_open <= stop:
        return "stop_loss_gap", day_open
    if day_open >= target:
        return "take_profit_gap", day_open
    if day_low <= stop:
        return "stop_loss", stop
    if day_high >= target:
        return "take_profit", target
    return None