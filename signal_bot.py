#!/usr/bin/env python3
"""
signal_bot.py
=============
A read-only trading SIGNAL bot: it does NOT place any trades. It pulls price
history, computes a moving-average crossover + RSI signal for each ticker on
your watchlist, and renders a self-contained HTML dashboard you open in a
browser. You still place any trade yourself in BMO InvestorLine (or wherever
you bank) -- this just tells you what the numbers are doing.

Why this shape: BMO InvestorLine has no public trading API, so there is no
safe/legal way to auto-execute orders there. This bot instead automates the
"should I look at this?" decision and leaves execution to you.

USAGE
-----
    pip install yfinance pandas
    python signal_bot.py

Edit the WATCHLIST dict below to change what's tracked. Re-run any time
(e.g. once a day after market close) to refresh dashboard.html.
"""

import json
import datetime as dt
from pathlib import Path

import pandas as pd
import yfinance as yf

from backtest import run_all_strategies, consensus_signal

# ----------------------------------------------------------------------------
# 1. WATCHLIST -- edit this. Grouped by sector just for display; the bot
#    treats every ticker the same. Use Yahoo Finance tickers (BMO/TSX names
#    get a ".TO" suffix, e.g. Royal Bank = "RY.TO").
# ----------------------------------------------------------------------------
WATCHLIST = {
    "Canadian Banks": ["RY.TO", "TD.TO", "BMO.TO", "BNS.TO", "CM.TO", "NA.TO"],
    "Canadian Broad Market": ["XIU.TO", "ZCN.TO"],
    "US Tech": ["AAPL", "MSFT", "NVDA", "GOOGL"],
    "US Broad Market": ["SPY", "QQQ"],
    "Energy": ["SU.TO", "CNQ.TO", "XLE"],
    "Airlines": ["AC.TO"],
    "Critical Minerals": ["GENM.TO"],
    "Gold": ["ABX.TO", "AEM.TO", "K.TO", "FNV.TO", "BTO.TO"],
}

# Strategy parameters
FAST_MA = 20
SLOW_MA = 50
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
LOOKBACK = "1y"

OUTPUT_HTML = Path(__file__).parent / "dashboard.html"


# ----------------------------------------------------------------------------
# 2. Indicators
# ----------------------------------------------------------------------------
def compute_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def classify(row_trend_now: bool, rsi: float) -> tuple[str, str]:
    """Returns (signal_label, css_class)."""
    if row_trend_now and rsi < RSI_OVERBOUGHT:
        return "BUY", "buy"
    if row_trend_now and rsi >= RSI_OVERBOUGHT:
        return "HOLD (overbought)", "hold"
    if (not row_trend_now) and rsi > RSI_OVERSOLD:
        return "SELL", "sell"
    return "HOLD (oversold)", "hold"


def analyze_ticker(ticker: str, sector: str) -> dict | None:
    hist = yf.Ticker(ticker).history(period=LOOKBACK, interval="1d")
    if hist.empty or len(hist) < SLOW_MA + 5:
        return None

    close = hist["Close"]
    sma_fast = close.rolling(FAST_MA).mean()
    sma_slow = close.rolling(SLOW_MA).mean()
    rsi = compute_rsi(close)

    trend_now = bool(sma_fast.iloc[-1] > sma_slow.iloc[-1])
    trend_series = (sma_fast > sma_slow).dropna()

    # find most recent crossover (trend flip) within the trend series
    days_since_cross = None
    if len(trend_series) > 1:
        flips = trend_series != trend_series.shift(1)
        flips.iloc[0] = False
        flip_idx = flips[flips].index
        if len(flip_idx):
            days_since_cross = int((trend_series.index[-1] - flip_idx[-1]).days)

    signal, css_class = classify(trend_now, float(rsi.iloc[-1]))
    is_fresh = days_since_cross is not None and days_since_cross <= 3

    price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2])
    pct_change = (price - prev_price) / prev_price * 100

    # last 30 closes, normalized 0-1, for a small sparkline
    spark_slice = close.tail(30)
    lo, hi = spark_slice.min(), spark_slice.max()
    spark = [0.5] * len(spark_slice) if hi == lo else \
        [round((v - lo) / (hi - lo), 3) for v in spark_slice.tolist()]

    # Backtest: run all five strategies over the same price history, so the
    # dashboard can show "how would each approach have performed" next to
    # "what's the live SMA-crossover signal right now".
    backtests = run_all_strategies(close)
    bt_list = [
        {
            "name": r.strategy,
            "return": r.total_return_pct,
            "win_rate": r.win_rate,
            "trades": r.num_trades,
            "max_dd": r.max_drawdown_pct,
        }
        for r in backtests
    ]

    consensus = consensus_signal(close)

    return {
        "ticker": ticker,
        "sector": sector,
        "price": round(price, 2),
        "pct_change": round(pct_change, 2),
        "sma_fast": round(float(sma_fast.iloc[-1]), 2),
        "sma_slow": round(float(sma_slow.iloc[-1]), 2),
        "rsi": round(float(rsi.iloc[-1]), 1),
        "signal": signal,
        "css_class": css_class,
        "fresh_cross": is_fresh,
        "days_since_cross": days_since_cross,
        "spark": spark,
        "backtests": bt_list,
        "consensus": consensus,
    }


# ----------------------------------------------------------------------------
# 3. Run
# ----------------------------------------------------------------------------
def run() -> list[dict]:
    results = []
    for sector, tickers in WATCHLIST.items():
        for t in tickers:
            try:
                row = analyze_ticker(t, sector)
                if row:
                    results.append(row)
                else:
                    print(f"  skip {t}: not enough data")
            except Exception as e:
                print(f"  error {t}: {e}")
    return results


def render_dashboard(rows: list[dict]) -> str:
    template = (Path(__file__).parent / "dashboard_template.html").read_text()
    generated_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return template.replace("__DATA__", json.dumps(rows)).replace(
        "__GENERATED_AT__", generated_at
    )


if __name__ == "__main__":
    print(f"Fetching {sum(len(v) for v in WATCHLIST.values())} tickers...")
    data = run()
    html = render_dashboard(data)
    OUTPUT_HTML.write_text(html)
    print(f"\nDone. {len(data)} tickers analyzed.")
    print(f"Open: {OUTPUT_HTML.resolve()}")
