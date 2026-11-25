"""
backtest.py
Daily, long-only, multi-stock portfolio backtester (event-driven loop).

Execution model (look-ahead bias se bachne ke liye):
  1. Signal din t ke CLOSE tak ke data se banta hai.
  2. Order din t+1 ke OPEN par execute hota hai (slippage + costs ke saath).
  3. Equity har din ke CLOSE par mark-to-market hoti hai.
  4. Long-only: SELL = existing position band karo (NSE delivery mein short allowed nahi).
  5. Aakhri din bachi positions close par band hoti hain (costs ke saath).

Input : data/signals/<model>_test_signals.csv, data/features/<SYMBOL>/1D.csv (sirf open/close)
Output: reports/backtest_<model>_equity.csv / _trades.csv / _metrics.json / _equity.png

Run (project root se):
    python -m smarttrade.backtest.backtest
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
from smarttrade.strategy.risk_management import (
    RiskConfig, check_exit, position_size, stop_and_target,
)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smarttrade.strategy.signal_generator import BUY, SELL  # noqa: E402

logger = logging.getLogger(__name__)

# smarttrade/backtest/backtest.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRADE_COLUMNS = [
    "symbol", "entry_date", "exit_date", "entry_price", "exit_price", "shares",
    "cost_basis", "proceeds", "pnl", "return_pct", "holding_days", "fees", "exit_reason",
]


# ----------------------------------------------------------------------
# 1. CONFIG + DATA CLASSES
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    position_pct: float = 0.20     # har position = current equity ka itna hissa
    max_positions: int = 5
    cost_bps: float = 10.0         # per side: brokerage + taxes + charges (approx)
    slippage_bps: float = 5.0      # per side
    risk_free_rate: float = 0.0    # annual; 0 rakhne se Sharpe thoda flatter hota hai
    trading_days: int = 252
    use_risk: bool = False         # False = purana behaviour (tumhare 12 tests safe)
    risk_per_trade: float = 0.01   # har trade mein equity ka max 1% risk
    atr_stop_mult: float = 2.0
    reward_risk: float = 2.0
    atr_period: int = 14

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital > 0 hona chahiye")
        if not 0 < self.position_pct <= 1:
            raise ValueError("position_pct (0, 1] ke beech hona chahiye")
        if self.max_positions < 1:
            raise ValueError("max_positions >= 1 hona chahiye")
        if self.cost_bps < 0 or self.slippage_bps < 0:
            raise ValueError("costs negative nahi ho sakte")


@dataclass
class Position:
    symbol: str
    shares: int
    entry_date: pd.Timestamp
    entry_idx: int
    entry_price: float  # slippage ke baad
    cost_basis: float   # cash jo actually gaya (fees ke saath)
    stop: float = 0.0
    target: float = 0.0


# ----------------------------------------------------------------------
# 2. LOADING
# ----------------------------------------------------------------------
def load_prices(features_dir: Path, timeframe: str = "1D") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features CSVs se sirf open/close padho. Return: (opens, closes), index=date, columns=symbols."""
    opens, closes = {}, {}
    for path in sorted(features_dir.glob(f"*/{timeframe}.csv")):
        df = pd.read_csv(path, index_col="date", parse_dates=True, usecols=["date", "open", "close"])
        opens[path.parent.name] = df["open"]
        closes[path.parent.name] = df["close"]
    if not opens:
        raise FileNotFoundError(f"{features_dir} mein '*/{timeframe}.csv' nahi mili. Phase 5 chalao.")
    return pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()

def load_ohlc_atr(features_dir: Path, timeframe: str = "1D", period: int = 14):
    """Return: opens, highs, lows, closes, atrs (index=date, columns=symbols).
    ATR yahin se compute hota hai (sirf us din tak ka data), to feature column ke naam par depend nahi."""
    o, h, l, c, a = {}, {}, {}, {}, {}
    for path in sorted(features_dir.glob(f"*/{timeframe}.csv")):
        df = pd.read_csv(path, index_col="date", parse_dates=True,
                         usecols=["date", "open", "high", "low", "close"])
        prev_close = df["close"].shift(1)
        tr = pd.concat([df["high"] - df["low"],
                        (df["high"] - prev_close).abs(),
                        (df["low"] - prev_close).abs()], axis=1).max(axis=1)
        name = path.parent.name
        o[name], h[name], l[name], c[name] = df["open"], df["high"], df["low"], df["close"]
        a[name] = tr.rolling(period).mean()
    if not o:
        raise FileNotFoundError(f"{features_dir} mein '*/{timeframe}.csv' nahi mili.")
    return tuple(pd.DataFrame(x).sort_index() for x in (o, h, l, c, a))

def load_signals(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} nahi mili. Pehle signal_generator chalao.")
    return pd.read_csv(path, index_col="date", parse_dates=True)


# ----------------------------------------------------------------------
# 3. ENGINE
# ----------------------------------------------------------------------
def _close_position(pos: Position, exit_date, exit_idx: int, exit_price: float, cost: float, reason: str):
    """Position band karo. Return: (cash proceeds, trade record)."""
    gross = pos.shares * exit_price
    proceeds = gross * (1 - cost)
    pnl = proceeds - pos.cost_basis
    record = {
        "symbol": pos.symbol,
        "entry_date": pos.entry_date,
        "exit_date": exit_date,
        "entry_price": pos.entry_price,
        "exit_price": exit_price,
        "shares": pos.shares,
        "cost_basis": pos.cost_basis,
        "proceeds": proceeds,
        "pnl": pnl,
        "return_pct": pnl / pos.cost_basis * 100,
        "holding_days": exit_idx - pos.entry_idx,
        "fees": gross * cost + pos.shares * pos.entry_price * cost,
        "exit_reason": reason,
    }
    return proceeds, record


def run_backtest(
    signals: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, config: BacktestConfig,
    highs: pd.DataFrame | None = None, lows: pd.DataFrame | None = None,
    atrs: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return: (equity_df, trades_df)
    config.use_risk=True ho to highs, lows, atrs zaroori hain (ATR stop, take profit, risk-based sizing).
    """
    if signals.empty or not {"symbol", "signal", "proba"}.issubset(signals.columns):
        raise ValueError("signals khaali hai ya 'symbol', 'signal', 'proba' columns missing hain")
    use_risk = config.use_risk
    if use_risk and (highs is None or lows is None or atrs is None):
        raise ValueError("use_risk=True ke liye highs, lows aur atrs dena zaroori hai")

    symbols = sorted(signals["symbol"].unique())
    missing = [s for s in symbols if s not in opens.columns or s not in closes.columns]
    if missing:
        raise ValueError(f"In symbols ka price data nahi mila: {missing}")

    dates = closes.index[closes.index >= signals.index.min()]
    if len(dates) < 3:
        raise ValueError("Backtest ke liye kam se kam 3 trading dates chahiye")
    opens, closes = opens.loc[dates, symbols], closes.loc[dates, symbols]
    if opens.isna().any().any() or closes.isna().any().any():
        raise ValueError("Prices mein NaN hai. Data cleaning check karo.")
    if use_risk:
        highs, lows, atrs = highs.loc[dates, symbols], lows.loc[dates, symbols], atrs.loc[dates, symbols]
        if highs.isna().any().any() or lows.isna().any().any():
            raise ValueError("High/Low mein NaN hai. Data cleaning check karo.")
        risk_cfg = RiskConfig(
            risk_per_trade=config.risk_per_trade, atr_stop_mult=config.atr_stop_mult,
            reward_risk=config.reward_risk, max_position_pct=config.position_pct,
            max_positions=config.max_positions,
        )

    sig_by_date = {d: g.set_index("symbol") for d, g in signals.groupby(level=0)}
    cost, slip = config.cost_bps / 1e4, config.slippage_bps / 1e4

    cash = config.initial_capital
    positions: dict[str, Position] = {}
    pending_exits: set[str] = set()
    pending_entries: list[tuple[str, float, float]] = []   # (symbol, proba, signal-day ATR)
    trades: list[dict] = []
    records: list[dict] = []

    for i, date in enumerate(dates):
        # ---- 1a) Kal ke SELL signals AAJ ke OPEN par ----
        for sym in sorted(pending_exits):
            pos = positions.pop(sym)
            price = opens.at[date, sym] * (1 - slip)
            proceeds, rec = _close_position(pos, date, i, price, cost, "sell_signal")
            cash += proceeds
            trades.append(rec)

        # ---- 1b) Kal ke BUY signals AAJ ke OPEN par ----
        if pending_entries:
            equity_open = cash + sum(p.shares * opens.at[date, s] for s, p in positions.items())
            for sym, _proba, atr_val in pending_entries:  # probability descending
                if sym in positions or len(positions) >= config.max_positions:
                    continue
                price = opens.at[date, sym] * (1 + slip)
                unit_cost = price * (1 + cost)
                budget = min(config.position_pct * equity_open, cash)
                shares = int(budget // unit_cost)
                stop = target = 0.0
                if use_risk:
                    if atr_val != atr_val or atr_val <= 0:   # NaN ya invalid ATR: skip
                        continue
                    shares = min(position_size(equity_open, cash, price, atr_val, risk_cfg), shares)
                    stop, target = stop_and_target(price, atr_val, risk_cfg)
                if shares < 1:
                    continue
                paid = shares * unit_cost
                cash -= paid
                positions[sym] = Position(sym, shares, date, i, price, paid, stop, target)

        # ---- 1c) Intraday stop-loss / take-profit (gap-safe, stop pehle) ----
        if use_risk:
            for sym in sorted(positions):
                pos = positions[sym]
                hit = check_exit(opens.at[date, sym], highs.at[date, sym],
                                 lows.at[date, sym], pos.stop, pos.target)
                if hit is None:
                    continue
                reason, fill = hit
                proceeds, rec = _close_position(pos, date, i, fill * (1 - slip), cost, reason)
                cash += proceeds
                trades.append(rec)
                del positions[sym]

        # ---- 2) AAJ ke CLOSE par equity mark-to-market ----
        positions_value = sum(p.shares * closes.at[date, s] for s, p in positions.items())
        records.append(
            {
                "date": date,
                "equity": cash + positions_value,
                "cash": cash,
                "positions_value": positions_value,
                "n_positions": len(positions),
            }
        )

        # ---- 3) AAJ ke signals -> KAL ke pending orders ----
        pending_exits, pending_entries = set(), []
        day_sig = sig_by_date.get(date)
        if day_sig is not None and i < len(dates) - 1:
            for sym, row in day_sig.iterrows():
                if row["signal"] == SELL and sym in positions:
                    pending_exits.add(sym)
                elif row["signal"] == BUY and sym not in positions:
                    atr_val = float(atrs.at[date, sym]) if use_risk else float("nan")
                    pending_entries.append((sym, float(row["proba"]), atr_val))
            pending_entries.sort(key=lambda x: -x[1])

    # ---- Aakhri din: bachi positions close par band ----
    last_idx, last_date = len(dates) - 1, dates[-1]
    for sym, pos in list(positions.items()):
        price = closes.at[last_date, sym] * (1 - slip)
        proceeds, rec = _close_position(pos, last_date, last_idx, price, cost, "end_of_backtest")
        cash += proceeds
        trades.append(rec)
    records[-1].update(equity=cash, cash=cash, positions_value=0.0, n_positions=0)

    equity_df = pd.DataFrame(records).set_index("date")
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return equity_df, trades_df


def buy_and_hold_benchmark(
    opens: pd.DataFrame, closes: pd.DataFrame, dates: pd.Index, symbols: list[str], config: BacktestConfig
) -> pd.Series:
    """
    Equal-weight buy&hold: strategy ke pehle possible trade wale din (dates[1]) ke OPEN par kharido,
    aakhri close par becho. Same costs aur slippage, taaki comparison fair rahe.
    """
    cost, slip = config.cost_bps / 1e4, config.slippage_bps / 1e4
    alloc = config.initial_capital / len(symbols)
    unit = opens.loc[dates[1], symbols] * (1 + slip) * (1 + cost)
    shares = np.floor(alloc / unit)
    cash_left = config.initial_capital - float((shares * unit).sum())

    eq = (closes.loc[dates, symbols] * shares).sum(axis=1) + cash_left
    eq.iloc[0] = config.initial_capital  # entry se pehle sab cash hai
    last = closes.loc[dates[-1], symbols] * (1 - slip) * (1 - cost)
    eq.iloc[-1] = float((shares * last).sum()) + cash_left
    return eq


# ----------------------------------------------------------------------
# 4. METRICS
# ----------------------------------------------------------------------
def performance_metrics(equity: pd.Series, config: BacktestConfig) -> dict:
    """Equity curve se return/risk metrics (strategy aur benchmark dono ke liye)."""
    if len(equity) < 3:
        raise ValueError("Metrics ke liye kam se kam 3 equity points chahiye")
    td = config.trading_days
    rets = equity.pct_change().dropna()
    years = len(rets) / td
    growth = equity.iloc[-1] / equity.iloc[0]

    rf_daily = (1 + config.risk_free_rate) ** (1 / td) - 1
    excess = rets - rf_daily
    std = rets.std(ddof=1)
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))

    drawdown = equity / equity.cummax() - 1
    under = drawdown < 0
    longest = int(under.groupby((~under).cumsum()).sum().max()) if under.any() else 0

    return {
        "total_return_pct": float((growth - 1) * 100),
        "cagr_pct": float((growth ** (1 / years) - 1) * 100) if growth > 0 and years > 0 else np.nan,
        "volatility_pct": float(std * np.sqrt(td) * 100),
        "sharpe": float(excess.mean() / std * np.sqrt(td)) if std > 0 else np.nan,
        "sortino": float(excess.mean() / downside * np.sqrt(td)) if downside > 0 else np.nan,
        "max_drawdown_pct": float(drawdown.min() * 100),
        "max_dd_duration_days": longest,
    }


def trade_metrics(trades: pd.DataFrame) -> dict:
    """Closed trades ke stats: win rate, profit factor, average hold, total fees."""
    if trades.empty:
        return {"n_trades": 0, "win_rate_pct": np.nan, "avg_win_pct": np.nan, "avg_loss_pct": np.nan,
                "profit_factor": np.nan, "avg_hold_days": np.nan, "total_fees": 0.0}

    wins, losses = trades[trades["pnl"] > 0], trades[trades["pnl"] <= 0]
    gross_profit = wins["pnl"].sum()
    gross_loss = -trades.loc[trades["pnl"] < 0, "pnl"].sum()
    if gross_loss > 0:
        profit_factor = float(gross_profit / gross_loss)
    else:
        profit_factor = np.inf if gross_profit > 0 else np.nan

    return {
        "n_trades": int(len(trades)),
        "win_rate_pct": float((trades["pnl"] > 0).mean() * 100),
        "avg_win_pct": float(wins["return_pct"].mean()) if len(wins) else np.nan,
        "avg_loss_pct": float(losses["return_pct"].mean()) if len(losses) else np.nan,
        "profit_factor": profit_factor,
        "avg_hold_days": float(trades["holding_days"].mean()),
        "total_fees": float(trades["fees"].sum()),
    }


# ----------------------------------------------------------------------
# 5. PLOT + SAVE
# ----------------------------------------------------------------------
def plot_equity(strategy: pd.Series, benchmark: pd.Series, path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(strategy.index, strategy, label="Strategy", linewidth=1.8)
    ax1.plot(benchmark.index, benchmark, label="Equal-weight Buy & Hold", linestyle="--")
    ax1.set_ylabel("Portfolio value (INR)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(alpha=0.3)

    dd = (strategy / strategy.cummax() - 1) * 100
    ax2.fill_between(dd.index, dd, 0, alpha=0.4, color="tab:red")
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _clean(obj):
    """JSON-safe: NaN/inf -> None, numpy types -> Python types."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
def main() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    p = argparse.ArgumentParser(description="Backtest the signal strategy")
    p.add_argument("--model", default="xgboost")
    p.add_argument("--timeframe", default="1D")
    p.add_argument("--features-dir", default=str(PROJECT_ROOT / "data" / "features"))
    p.add_argument("--signals-dir", default=str(PROJECT_ROOT / "data" / "signals"))
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--capital", type=float, default=100_000.0)
    p.add_argument("--position-pct", type=float, default=0.20)
    p.add_argument("--max-positions", type=int, default=5)
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--slippage-bps", type=float, default=5.0)
    p.add_argument("--risk-free", type=float, default=0.0)
    args = p.parse_args()

    cfg = BacktestConfig(
        initial_capital=args.capital, position_pct=args.position_pct, max_positions=args.max_positions,
        cost_bps=args.cost_bps, slippage_bps=args.slippage_bps, risk_free_rate=args.risk_free,
    )
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    signals = load_signals(Path(args.signals_dir) / f"{args.model}_test_signals.csv")
    opens, closes = load_prices(Path(args.features_dir), args.timeframe)

    equity_df, trades = run_backtest(signals, opens, closes, cfg)
    symbols = sorted(signals["symbol"].unique())
    benchmark = buy_and_hold_benchmark(opens, closes, equity_df.index, symbols, cfg)

    perf = performance_metrics(equity_df["equity"], cfg)
    bench_perf = performance_metrics(benchmark, cfg)
    tstats = trade_metrics(trades)
    exposure = float((equity_df["positions_value"] / equity_df["equity"]).mean() * 100)

    period = f"{equity_df.index[0].date()} -> {equity_df.index[-1].date()}"
    pd.set_option("display.width", 160)
    print(f"\nModel: {args.model} | Period: {period} | {len(equity_df)} trading days")
    print(f"Config: {asdict(cfg)}")
    print("\n=== PERFORMANCE (after costs & slippage) ===")
    print(pd.DataFrame({"strategy": perf, "buy_and_hold": bench_perf}).round(3).to_string())
    print(f"\nAverage exposure (invested share of equity): {exposure:.1f}%")
    print("\n=== TRADE STATS (strategy) ===")
    for k, v in tstats.items():
        print(f"{k:>16}: {v:,.3f}" if isinstance(v, float) else f"{k:>16}: {v}")
    if not trades.empty:
        print("\nExit reasons:", trades["exit_reason"].value_counts().to_dict())
        print("\nPer-symbol P&L:")
        print(trades.groupby("symbol")["pnl"].agg(["count", "sum"]).round(1).to_string())

    prefix = reports_dir / f"backtest_{args.model}"
    equity_df.assign(benchmark=benchmark).to_csv(f"{prefix}_equity.csv")
    trades.to_csv(f"{prefix}_trades.csv", index=False)
    with open(f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            _clean({"model": args.model, "period": period, "config": asdict(cfg), "strategy": perf,
                    "buy_and_hold": bench_perf, "trade_stats": tstats, "avg_exposure_pct": exposure}),
            f, indent=2,
        )
    plot_equity(equity_df["equity"], benchmark, Path(f"{prefix}_equity.png"),
                f"{args.model}: Strategy vs Buy & Hold ({period})")
    logger.info("Saved backtest reports -> %s", reports_dir)


if __name__ == "__main__":
    main()