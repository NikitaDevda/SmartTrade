import argparse
from pathlib import Path

from smarttrade.backtest import backtest as bt

p = argparse.ArgumentParser()
p.add_argument("--signals", required=True)
args = p.parse_args()

o, h, l, c, a = bt.load_ohlc_atr(Path("data/features"))
signals = bt.load_signals(Path(args.signals))

for label, use_risk in [("NO RISK (sell signal only)", False), ("WITH ATR STOP / TARGET", True)]:
    cfg = bt.BacktestConfig(use_risk=use_risk)
    eq, tr = bt.run_backtest(signals, o, c, cfg, highs=h, lows=l, atrs=a)
    print(f"\n=== {label} ===")
    print({k: round(v, 3) for k, v in bt.performance_metrics(eq["equity"], cfg).items()})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in bt.trade_metrics(tr).items()})
    print(tr["exit_reason"].value_counts().to_dict())