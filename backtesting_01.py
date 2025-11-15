import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from binance.client import Client
from backtesting import Backtest, Strategy
import statsmodels.api as sm

# ---------------- CONFIG ----------------
SYMBOLS = {
    "TRBUSDT": "FILUSDT",
    "IOTAUSDT": "ONEUSDT",
    "UNIUSDT": "DENTUSDT"
}



START, END   = "2025-07-12", "2025-10-11"
INTERVAL     = Client.KLINE_INTERVAL_1MINUTE

CASH, COMM   = 10_000, 0.0004
ROLL_WIN     = 96
TRAIN_DAYS   = 15
TEST_DAYS    = 5
ENTRY_TH     = 2.0
EXIT_TH      = 0.5

API_KEY = ""
API_SECRET = ""

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s: %(message)s")


# ---------------- HELPERS ----------------
def fetch_klines(client, symbol, start, end, interval):
    gen = client.futures_historical_klines_generator(symbol, interval, start, end)
    cols = ['ts', 'Open', 'High', 'Low', 'Close', 'Volume', 'ct', 'qav', 'nt', 'tbb', 'tbq', 'ig']
    df = pd.DataFrame(list(gen), columns=cols)
    if df.empty:
        raise RuntimeError(f"No data for {symbol}")
    df['ts'] = pd.to_datetime(df['ts'], unit='ms')
    df.set_index('ts', inplace=True)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].apply(pd.to_numeric)
    df['log'] = np.log(df['Close'])
    return df


def engle_granger(y, x):
    x_const = sm.add_constant(x)
    model = sm.OLS(y, x_const).fit()
    alpha, beta = model.params.iloc[0], model.params.iloc[1]
    resid = model.resid
    return alpha, beta, resid


def compute_zscore(spread, window=ROLL_WIN):
    mu = spread.rolling(window, min_periods=1).mean()
    sigma = spread.rolling(window, min_periods=1).std(ddof=0).replace(0, np.nan)
    return (spread - mu) / sigma


def load_data_walkforward(Y_SYM, X_SYM):
    client = Client(API_KEY, API_SECRET)
    with tqdm(total=2, desc=f"Download {Y_SYM}-{X_SYM}") as bar:
        df_y = fetch_klines(client, Y_SYM, START, END, INTERVAL); bar.update(1)
        df_x = fetch_klines(client, X_SYM, START, END, INTERVAL); bar.update(1)

    idx = df_y.index.intersection(df_x.index)
    df_y, df_x = df_y.loc[idx].copy(), df_x.loc[idx].copy()

    df = pd.DataFrame(index=df_y.index)
    df['y'] = df_y['log']
    df['x'] = df_x['log']
    df['alpha'] = np.nan
    df['beta'] = np.nan
    df['spread'] = np.nan
    df['zscore'] = np.nan

    bars_per_day = int(24 * 60 / 1)
    train_len = TRAIN_DAYS * bars_per_day
    test_len = TEST_DAYS * bars_per_day

    if train_len + test_len > len(df):
        raise RuntimeError(f"Not enough data for {Y_SYM}-{X_SYM}")

    start_idx = 0
    while start_idx + train_len + test_len <= len(df):
        y_train = df['y'].iloc[start_idx:start_idx + train_len]
        x_train = df['x'].iloc[start_idx:start_idx + train_len]

        alpha, beta, _ = engle_granger(y_train, x_train)

        test_start = start_idx + train_len
        test_end = test_start + test_len
        y_test = df['y'].iloc[test_start:test_end]
        x_test = df['x'].iloc[test_start:test_end]

        spread_train = y_train - (alpha + beta * x_train)
        spread_test = y_test - (alpha + beta * x_test)

        combined = pd.concat([spread_train, spread_test])
        z_combined = compute_zscore(combined, window=ROLL_WIN)

        df.loc[spread_test.index, 'alpha'] = alpha
        df.loc[spread_test.index, 'beta'] = beta
        df.loc[spread_test.index, 'spread'] = spread_test.values
        df.loc[spread_test.index, 'zscore'] = z_combined.loc[spread_test.index].values

        start_idx += test_len

    res = pd.DataFrame(index=df.index)
    raw_spread = df['spread']
    masked = raw_spread.dropna()
    if masked.empty:
        raise RuntimeError("No test-period rows found")

    min_sp = masked.min()
    shift = 0.0
    if min_sp <= 0:
        shift = -min_sp + 1e-6
    scale = 1000.0
    price = (raw_spread + shift) * scale + 1e-6

    res['Open'] = price
    res['High'] = price
    res['Low'] = price
    res['Close'] = price
    res['y_log'] = df['y']
    res['x_log'] = df['x']
    res['alpha'] = df['alpha']
    res['beta'] = df['beta']
    res['zscore'] = df['zscore']
    res['raw_spread'] = df['spread']
    res = res.dropna()

    res.attrs['price_shift'] = shift
    res.attrs['price_scale'] = scale

    return res


# ---------------- STRATEGY ----------------
class PairsTrading(Strategy):
    entry_th = ENTRY_TH
    exit_th = EXIT_TH
    risk_per_trade = 0.1

    def init(self):
        pass

    def next(self):
        z = float(self.data.zscore[-1])
        if np.isnan(z):
            return
        price = float(self.data.Close[-1])
        size = max(1, int(self.equity * self.risk_per_trade / price))

        if not self.position:
            if z > self.entry_th:
                self.sell(size=size)
            elif z < -self.entry_th:
                self.buy(size=size)
        else:
            if abs(z) < self.exit_th:
                self.position.close()


# ---------------- MAIN ----------------
def main():
    results = []
    for Y_SYM, X_SYM in SYMBOLS.items():
        print(f"\n🚀 Running pair {Y_SYM} vs {X_SYM}")
        try:
            df = load_data_walkforward(Y_SYM, X_SYM)
            bt = Backtest(df, PairsTrading, cash=CASH, commission=COMM,
                          exclusive_orders=True, finalize_trades=True)

            stats = bt.run()
            if stats['# Trades'] == 0:
                print("⚠️ No trades for this pair.")
                continue

            best = bt.optimize(entry_th=[1.5, 2.0, 2.5],
                               exit_th=[0.0, 0.25, 0.5],
                               maximize='Equity Final [$]')

            opt_entry, opt_exit = best._strategy.entry_th, best._strategy.exit_th
            print(f"✅ Optimized: entry={opt_entry}, exit={opt_exit}")
            print(best)
            # Save plot for this pair
            out_file = f"pairs_{Y_SYM}_{X_SYM}_optimised.html"
            bt.plot(filename=out_file)
            print(f"📈 Plot saved → {out_file}")

            results.append({
                "Y": Y_SYM,
                "X": X_SYM,
                "entry_th": opt_entry,
                "exit_th": opt_exit,
                "Final Equity": best['Equity Final [$]'],
                "Trades": best['# Trades']
            })

        except Exception as e:
            print(f"❌ Failed for {Y_SYM}-{X_SYM}: {e}")

    # summary table
    if results:
        df_res = pd.DataFrame(results)
        print("\n📊 Optimized Summary")
        print(df_res.to_string(index=False))
        df_res.to_csv("optimized_summary.csv", index=False)
        print("\n💾 Summary saved to optimized_summary.csv")


if __name__ == "__main__":
    main()
