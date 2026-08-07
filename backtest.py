"""
backtest.py
===========
A small backtest engine plus five strategies, all run through the same
simulator so their results are directly comparable (same commission,
same starting capital, same position-sizing rule).

STRATEGIES
----------
1. sma_crossover   -- your Pine Script strategy, ported: 20/50-day SMA,
                       always in the market, reverses long<->short on
                       every crossover.
2. rsi_reversion    -- long-only mean reversion: buy when RSI dips below
                       30 (oversold), sell back to flat when RSI rises
                       above 70 (overbought).
3. macd_crossover   -- MACD line (12/26 EMA) vs its 9-day signal line,
                       same always-in-market reversal style as #1.
4. bollinger_breakout -- breakout, not reversion: go long on a close
                       above the upper band, short on a close below the
                       lower band, exit to flat when price returns to
                       the middle band (20-day SMA).
5. buy_and_hold     -- benchmark: buy once at the start, hold throughout.
                       No skill involved -- this is what "doing nothing"
                       would have earned, for comparison.

All position sizing = 100% of equity at entry. Commission = 0.05% of
trade value, charged on every entry and exit. Orders fill at that bar's
close (no slippage/intrabar modeling).
"""

from dataclasses import dataclass, field


@dataclass
class BacktestResult:
    strategy: str
    total_return_pct: float
    win_rate: float
    num_trades: int
    max_drawdown_pct: float
    final_equity: float
    trades: list = field(default_factory=list)


# ----------------------------------------------------------------------------
# Generic simulator: takes a per-bar target position (-1 / 0 / 1) and turns
# position CHANGES into trades. Every strategy below just needs to produce
# that position series; the money math lives here, once, so every strategy
# is judged by identical rules.
# ----------------------------------------------------------------------------
def simulate(close_series, positions, strategy_name, commission=0.0005, initial_capital=10000.0):
    n = len(close_series)
    if n < 3:
        return None

    equity = initial_capital
    peak_equity = initial_capital
    max_dd = 0.0

    position = 0
    entry_price = None
    qty = 0.0
    trades = []

    for i in range(n):
        price = close_series.iloc[i]
        target = positions[i]

        if target != position:
            if position != 0:
                if position == 1:
                    pnl_pct = (price - entry_price) / entry_price * 100
                    equity += (price - entry_price) * qty
                else:
                    pnl_pct = (entry_price - price) / entry_price * 100
                    equity += (entry_price - price) * qty
                equity -= (qty * price) * commission
                trades.append(pnl_pct)

            if target != 0:
                equity -= equity * commission
                qty = equity / price
                entry_price = price
            else:
                qty = 0.0
                entry_price = None
            position = target

        mtm = _mark_to_market(equity, position, entry_price, qty, price)
        peak_equity = max(peak_equity, mtm)
        if peak_equity > 0:
            max_dd = max(max_dd, (peak_equity - mtm) / peak_equity * 100)

    final_price = close_series.iloc[-1]
    final_equity = _mark_to_market(equity, position, entry_price, qty, final_price)
    total_return_pct = (final_equity - initial_capital) / initial_capital * 100
    win_rate = (sum(1 for t in trades if t > 0) / len(trades) * 100) if trades else 0.0

    return BacktestResult(
        strategy=strategy_name,
        total_return_pct=round(total_return_pct, 2),
        win_rate=round(win_rate, 1),
        num_trades=len(trades),
        max_drawdown_pct=round(max_dd, 2),
        final_equity=round(final_equity, 2),
        trades=[round(t, 2) for t in trades],
    )


def _mark_to_market(cash_equity, position, entry_price, qty, price):
    if position == 0 or entry_price is None:
        return cash_equity
    if position == 1:
        return cash_equity + (price - entry_price) * qty
    return cash_equity + (entry_price - price) * qty


# ----------------------------------------------------------------------------
# Strategy 1: SMA crossover (the Pine Script) -- always in market
# ----------------------------------------------------------------------------
def sma_crossover_positions(close, fast_len=20, slow_len=50):
    fast_ma = close.rolling(fast_len).mean()
    slow_ma = close.rolling(slow_len).mean()
    positions = []
    for i in range(len(close)):
        f, s = fast_ma.iloc[i], slow_ma.iloc[i]
        if f != f or s != s:  # NaN check
            positions.append(0)
        else:
            positions.append(1 if f > s else -1)
    return positions


# ----------------------------------------------------------------------------
# Strategy 2: RSI mean reversion -- long-only
# ----------------------------------------------------------------------------
def rsi_reversion_positions(close, period=14, oversold=30, overbought=70):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    rsi = 100 - (100 / (1 + rs))

    positions = []
    state = 0
    for i in range(len(close)):
        r = rsi.iloc[i]
        if r != r:
            positions.append(0)
            continue
        if state == 0 and r < oversold:
            state = 1
        elif state == 1 and r > overbought:
            state = 0
        positions.append(state)
    return positions


# ----------------------------------------------------------------------------
# Strategy 3: MACD crossover -- always in market, same reversal style as SMA
# ----------------------------------------------------------------------------
def macd_crossover_positions(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()

    positions = []
    for i in range(len(close)):
        if i < slow:
            positions.append(0)
        else:
            positions.append(1 if macd.iloc[i] > signal_line.iloc[i] else -1)
    return positions


# ----------------------------------------------------------------------------
# Strategy 4: Bollinger Band breakout -- long/short, flat on mean-reversion exit
# ----------------------------------------------------------------------------
def bollinger_breakout_positions(close, period=20, num_std=2):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std

    positions = []
    state = 0
    for i in range(len(close)):
        if mid.iloc[i] != mid.iloc[i]:
            positions.append(0)
            continue
        price = close.iloc[i]
        if state == 0:
            if price > upper.iloc[i]:
                state = 1
            elif price < lower.iloc[i]:
                state = -1
        elif state == 1 and price < mid.iloc[i]:
            state = 0
        elif state == -1 and price > mid.iloc[i]:
            state = 0
        positions.append(state)
    return positions


# ----------------------------------------------------------------------------
# Strategy 5: Buy & hold -- the benchmark
# ----------------------------------------------------------------------------
def buy_and_hold_positions(close):
    return [1] * len(close)


# ----------------------------------------------------------------------------
# Run all five and return a list of BacktestResult, in a fixed display order
# ----------------------------------------------------------------------------
STRATEGIES = [
    ("SMA cross", lambda c: sma_crossover_positions(c, 20, 50)),
    ("RSI reversion", lambda c: rsi_reversion_positions(c, 14, 30, 70)),
    ("MACD cross", lambda c: macd_crossover_positions(c, 12, 26, 9)),
    ("Bollinger breakout", lambda c: bollinger_breakout_positions(c, 20, 2)),
    ("Buy & hold", buy_and_hold_positions),
]


def run_all_strategies(close_series, commission=0.0005, initial_capital=10000.0):
    """Returns a list of BacktestResult (or skips a strategy if too little
    history), in the fixed order defined by STRATEGIES above."""
    results = []
    min_bars = 60  # enough for the slowest strategy (50-day SMA) plus buffer
    if len(close_series) < min_bars:
        return results
    for name, positions_fn in STRATEGIES:
        positions = positions_fn(close_series)
        result = simulate(close_series, positions, name, commission, initial_capital)
        if result:
            results.append(result)
    return results


# ----------------------------------------------------------------------------
# Consensus signal: what is each strategy saying RIGHT NOW (today's bar),
# independent of backtest returns. Buy & hold is excluded from the vote --
# it's a benchmark, always long by definition, and would just water down
# the vote toward "bullish" regardless of actual market conditions.
# ----------------------------------------------------------------------------
VOTE_STRATEGIES = [(n, f) for n, f in STRATEGIES if n != "Buy & hold"]


def consensus_signal(close_series):
    total = len(VOTE_STRATEGIES)
    votes = {}
    for name, positions_fn in VOTE_STRATEGIES:
        positions = positions_fn(close_series)
        votes[name] = positions[-1] if positions else 0

    score = sum(votes.values())
    bullish = sum(1 for v in votes.values() if v == 1)
    bearish = sum(1 for v in votes.values() if v == -1)
    neutral = total - bullish - bearish

    if score == total:
        label, css_class = "STRONG BUY", "buy"
    elif score >= 2:
        label, css_class = "BUY", "buy"
    elif score == -total:
        label, css_class = "STRONG SELL", "sell"
    elif score <= -2:
        label, css_class = "SELL", "sell"
    else:
        label, css_class = "MIXED", "hold"

    return {
        "label": label,
        "css_class": css_class,
        "score": score,
        "bullish": bullish,
        "bearish": bearish,
        "neutral": neutral,
        "total": total,
        "votes": votes,
    }


# Backwards-compatible single-strategy entry point (used by earlier code).
def backtest_sma_crossover(close_series, fast_len=20, slow_len=50, commission=0.0005, initial_capital=10000.0):
    if len(close_series) < slow_len + 2:
        return None
    positions = sma_crossover_positions(close_series, fast_len, slow_len)
    return simulate(close_series, positions, "SMA cross", commission, initial_capital)
