import os, pickle, logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from itertools import combinations
from binance.client import Client
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

# ---------------- CONFIG ----------------
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BCHUSDT", "XRPUSDT", "LTCUSDT", "TRXUSDT", "ETCUSDT", "LINKUSDT", "XLMUSDT", "ADAUSDT",
    "XMRUSDT", "DASHUSDT", "ZECUSDT", "XTZUSDT", "BNBUSDT", "ATOMUSDT", "ONTUSDT", "IOTAUSDT", "BATUSDT",
    "NEOUSDT", "QTUMUSDT", "IOSTUSDT", "THETAUSDT", "ALGOUSDT", "ZILUSDT", "KNCUSDT", "ZRXUSDT", "COMPUSDT", "OMGUSDT",
    "DOGEUSDT", "KAVAUSDT", "BANDUSDT", "RLCUSDT", "WAVESUSDT", "MKRUSDT", "SNXUSDT", "DOTUSDT", "DEFIUSDT",
    "YFIUSDT", "BALUSDT", "CRVUSDT", "TRBUSDT", "RUNEUSDT", "SUSHIUSDT", "EGLDUSDT", "SOLUSDT", "ICXUSDT", "STORJUSDT",
    "BLZUSDT", "UNIUSDT", "AVAXUSDT", "FTMUSDT", "ENJUSDT", "FLMUSDT", "RENUSDT", "KSMUSDT", "NEARUSDT", "AAVEUSDT",
    "FILUSDT", "RSRUSDT", "LRCUSDT", "OCEANUSDT", "BELUSDT", "AXSUSDT", "ALPHAUSDT", "ZENUSDT", "SKLUSDT", "GRTUSDT",
    "1INCHUSDT", "CHZUSDT", "SANDUSDT", "LITUSDT", "UNFIUSDT", "REEFUSDT", "RVNUSDT", "SFPUSDT", "XEMUSDT",
    "BTCSTUSDT", "COTIUSDT", "MANAUSDT", "HBARUSDT", "ONEUSDT", "LINAUSDT", "STMXUSDT", "DENTUSDT",
    "CELRUSDT", "OGNUSDT", "SCUSDT", "DGBUSDT", "1000SHIBUSDT", "BAKEUSDT", "GTCUSDT"
]


START, END = "2025-07-12", "2025-10-13"
INTERVAL = Client.KLINE_INTERVAL_1MINUTE
ROLL_WIN = 96
TRAIN_DAYS = 15
TEST_DAYS = 5

API_KEY = ""
API_SECRET = ""

CACHE_FILE = f"cache_{START}_{END}_{INTERVAL}.pkl"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s: %(message)s")


# ---------------- DATA ----------------
def fetch_klines(client, symbol, start, end, interval):
    gen = client.futures_historical_klines_generator(symbol, interval, start, end)
    cols = ['ts','Open','High','Low','Close','Volume','ct','qav','nt','tbb','tbq','ig']
    df = pd.DataFrame(list(gen), columns=cols)
    if df.empty:
        raise RuntimeError(f"No data for {symbol}")
    df['ts'] = pd.to_datetime(df['ts'], unit='ms')
    df.set_index('ts', inplace=True)
    df = df[['Close']].apply(pd.to_numeric)
    df['log'] = np.log(df['Close'])
    return df

from concurrent.futures import ThreadPoolExecutor, as_completed

def load_all_data(symbols):
    data = {}
    if os.path.exists(CACHE_FILE):
        logging.info("Loading existing cache...")
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)

    client = Client(API_KEY, API_SECRET)
    max_workers = 4  # number of parallel workers

    def fetch_symbol(sym):
        if sym in data:
            return sym, data[sym]  # already cached
        try:
            df = fetch_klines(client, sym, START, END, INTERVAL)
            return sym, df
        except Exception as e:
            logging.error(f"Error downloading {sym}: {e}")
            return sym, None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_symbol, sym): sym for sym in symbols}
        with tqdm(total=len(symbols), desc="Downloading symbols") as bar:
            for future in as_completed(futures):
                sym, df = future.result()
                if df is not None:
                    data[sym] = df
                    # Save cache after each successful fetch
                    with open(CACHE_FILE, "wb") as f:
                        pickle.dump(data, f)
                bar.update(1)

    logging.info(f"Data cached in {CACHE_FILE}")
    return data

# ---------------- STATS ----------------
def engle_granger(y, x):
    """
    OLS y ~ const + x -> returns alpha, beta, resid, pval
    use iloc to avoid pandas future warning
    """
    x_const = sm.add_constant(x)
    model = sm.OLS(y, x_const).fit()
    alpha, beta = model.params.iloc[0], model.params.iloc[1]
    resid = model.resid
    pval = adfuller(resid, maxlag=10, autolag='AIC')[1]
    return alpha, beta, resid, pval

def compute_zscore(spread, window=ROLL_WIN):
    mu = spread.rolling(window).mean()
    sigma = spread.rolling(window).std()
    return (spread - mu) / sigma


# ---------------- WALK-FORWARD ----------------
def walk_forward(y, x, train_days=TRAIN_DAYS, test_days=TEST_DAYS):
    bars_per_day = 1440
    train_len = train_days * bars_per_day
    test_len = test_days * bars_per_day
    results = []

    start_idx = 0
    while start_idx + train_len + test_len <= len(y):
        y_train = y.iloc[start_idx:start_idx+train_len]
        x_train = x.iloc[start_idx:start_idx+train_len]
        alpha, beta, resid, pval = engle_granger(y_train, x_train)

        y_test = y.iloc[start_idx+train_len:start_idx+train_len+test_len]
        x_test = x.iloc[start_idx+train_len:start_idx+train_len+test_len]
        spread = y_test - (alpha + beta * x_test)
        zscore = compute_zscore(spread)

        results.append({
            "start": y_train.index[0],
            "end": y_test.index[-1],
            "alpha": float(alpha),
            "beta": float(beta),
            "pval": float(pval),
            "last_spread": float(spread.iloc[-1]) if len(spread) > 0 else np.nan,
            "last_z": float(zscore.iloc[-1]) if len(zscore) > 0 else np.nan,
            "z_cross": int(((zscore > 2) | (zscore < -2)).sum())
        })
        start_idx += test_len
    return results


# ---------------- SUMMARY ----------------
def summarize_pair(results):
    """
    Returns summary including average metrics AND the last alpha/beta/pval/spread/z used
    for the most recent test window (so you can hardcode those in live).
    """
    if not results:
        return {
            "avg_beta": np.nan,
            "avg_pval": np.nan,
            "cointegration_windows": 0,
            "total_windows": 0,
            "z_crosses": 0,
            "tradeable": False,
            "last_alpha": np.nan,
            "last_beta": np.nan,
            "last_pval": np.nan,
            "last_spread": np.nan,
            "last_z": np.nan,
            "last_start": None,
            "last_end": None
        }

    pvals = [r["pval"] for r in results]
    betas = [r["beta"] for r in results]
    z_crosses = sum(r["z_cross"] for r in results)

    cointegrated = [p for p in pvals if p < 0.05]
    last = results[-1]

    return {
        "avg_beta": np.mean(betas),
        "avg_pval": np.mean(pvals),
        "cointegration_windows": len(cointegrated),
        "total_windows": len(results),
        "z_crosses": z_crosses,
        # last-window values (what you asked for)
        "last_alpha": last.get("alpha", np.nan),
        "last_beta": last.get("beta", np.nan),
        "last_pval": last.get("pval", np.nan),
        "last_spread": last.get("last_spread", np.nan),
        "last_z": last.get("last_z", np.nan),
        "last_start": last.get("start"),
        "last_end": last.get("end")
    }


# ---------------- MAIN ----------------
def main():
    data = load_all_data(SYMBOLS)
    pairs = list(combinations(SYMBOLS, 2))
    all_summaries = []

    for y_sym, x_sym in tqdm(pairs, desc="Testing pairs"):
        try:
            y, x = data[y_sym]['log'], data[x_sym]['log']
            results = walk_forward(y, x)
            summary = summarize_pair(results)
            summary.update({
                "pair": f"{y_sym}-{x_sym}"
            })
            all_summaries.append(summary)
        except Exception as e:
            logging.error(f"Error with {y_sym}-{x_sym}: {e}")

    df = pd.DataFrame(all_summaries)

    # sort only by avg_pval ascending (lowest first)
    df.sort_values("avg_pval", ascending=True, inplace=True)

    # reorder columns for readable CSV (put key last-window fields up front)
    cols_order = [
        "pair", "avg_beta", "avg_pval", "cointegration_windows", "total_windows",
        "z_crosses",
        "last_alpha", "last_beta", "last_pval", "last_spread", "last_z",
        "last_start", "last_end"
    ]
    # keep any other columns that might exist
    final_cols = [c for c in cols_order if c in df.columns] + [c for c in df.columns if c not in cols_order]

    print("\n=== Best Pairs Summary ===")
    print(df[final_cols].head(20).to_string(index=False))

    df.to_csv("pairs_summary.csv", index=False, columns=final_cols)
    logging.info("Summary saved to pairs_summary.csv")

if __name__ == "__main__":
    main()
