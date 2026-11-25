import glob
import pandas as pd

files = glob.glob("data/features/*/1D.csv")
print(files)
df = pd.concat(
    [pd.read_csv(f, index_col="date", parse_dates=True).assign(symbol=f) for f in files]
).sort_index()
df = df.dropna(subset=["future_return_1d"])
df["up"] = df["future_return_1d"] > 0

cut = pd.Timestamp("2025-12-08")  # tumhare backtest ki start date
print("train UP rate:", round(df.loc[df.index < cut, "up"].mean(), 3))
print("test  UP rate:", round(df.loc[df.index >= cut, "up"].mean(), 3))