"""Hourly Solana Trading Bot Challenge entry: ranked momentum, volatility sizing, drawdown guard.

The bot reads hourly bars of seven Solana assets and keeps its own close history. Every four bars
it scores each asset on blended momentum, 60 percent of its 6 bar return plus 40 percent of its
24 bar return, over its 24 bar realised volatility. An asset ranks only while it trades above its
12 bar average and its blended momentum is positive. The best two are held, each sized by
volatility targeting, equity times 0.0025 divided by hourly volatility, capped at the 25 percent
weight limit, and then multiplied by market breadth, the share of the universe above its 12 bar
average. Calm assets get more room than wild ones, and a broad downtrend shrinks every position.

Three guards keep the book defensive. A held asset is sold when its fast 6 bar momentum turns
negative or it falls 8 percent below entry. At portfolio level, if equity falls 5 percent from
its peak, everything is sold and the bot stays in cash until the drawdown is back under 2
percent and at least half the universe trades above its 12 bar average. Sells settle at the
next open, so replacement buys wait one bar.

Speaks agent-fun/bars-replay/v1 through the kit's Python shim in vendor/.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

FAST_BARS = 6
SLOW_BARS = 24
TREND_BARS = 12
VOL_BARS = 24
TOP_N = 2
REBALANCE_BARS = 4
TARGET_HOURLY_VOL = 0.0025
STOP_LOSS = 0.08
DRAWDOWN_GUARD = 0.05
DRAWDOWN_RESUME = 0.02
BREADTH_RESUME = 0.5
MAX_SLIPPAGE_BPS = 10000

closes = {}
entry_price = {}
equity_peak = 0
risk_off = False
next_rebalance = SLOW_BARS
pending = None


def sma(xs, n):
    return sum(xs[-n:]) / n if len(xs) >= n else None


def ret(xs, n):
    return xs[-1] / xs[-1 - n] - 1.0 if len(xs) > n else None


def realised_vol(xs, n):
    if len(xs) <= n:
        return None
    rs = [xs[i] / xs[i - 1] - 1.0 for i in range(len(xs) - n, len(xs))]
    avg = sum(rs) / len(rs)
    return math.sqrt(sum((r - avg) ** 2 for r in rs) / (len(rs) - 1))


def update_history(state):
    for symbol, seen in closes.items():
        bar = state.latest.get(symbol)
        if bar is None:
            continue
        price = int(bar["c"])
        if not seen or seen[-1] != price:
            seen.append(price)


def forget(symbols):
    for symbol in symbols:
        entry_price.pop(symbol, None)


def sells(state, symbols):
    return [
        {"side": "sell", "symbol": s, "qty": state.positions[s].qty, "max_slippage_bps": MAX_SLIPPAGE_BPS}
        for s in symbols
        if s in state.positions
    ]


def sell_all(state):
    global pending
    pending = []
    held = list(state.positions)
    forget(held)
    return sells(state, held)


def buy_orders(state, wanted):
    cash = state.cash
    cap = int(state.hello["caps"]["max_weight_bps"]) / 10000
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    orders = []
    for symbol, weight in wanted:
        if symbol in state.positions or state.close(symbol) is None:
            continue
        notional = min(int(state.equity * weight), int(state.equity * cap), cash)
        if notional < min_notional:
            continue
        orders.append({"side": "buy", "symbol": symbol, "notional_quote_units": notional, "max_slippage_bps": MAX_SLIPPAGE_BPS})
        cash -= notional
    return orders


def breadth():
    above = 0
    counted = 0
    for xs in closes.values():
        trend = sma(xs, TREND_BARS)
        if trend is None:
            continue
        counted += 1
        if xs[-1] > trend:
            above += 1
    return above / counted if counted else 0.0


def rank():
    scored = []
    for symbol, xs in closes.items():
        trend = sma(xs, TREND_BARS)
        fast = ret(xs, FAST_BARS)
        slow = ret(xs, SLOW_BARS)
        vol = realised_vol(xs, VOL_BARS)
        if trend is None or fast is None or slow is None or vol is None or vol <= 0:
            continue
        blended = 0.6 * fast + 0.4 * slow
        if xs[-1] <= trend or blended <= 0:
            continue
        scored.append((blended / vol, symbol, vol))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return scored[:TOP_N]


def update_guard(state):
    global equity_peak, risk_off
    equity_peak = max(equity_peak, state.equity)
    drawdown = 1.0 - state.equity / equity_peak if equity_peak else 0.0
    if risk_off:
        if drawdown <= DRAWDOWN_RESUME and breadth() >= BREADTH_RESUME:
            risk_off = False
    elif drawdown >= DRAWDOWN_GUARD:
        risk_off = True
    return drawdown


def on_batch(state, batch):
    global pending, next_rebalance
    update_history(state)
    update_guard(state)

    if risk_off:
        return sell_all(state) if state.positions else []

    weak = []
    for symbol in state.positions:
        xs = closes[symbol]
        fast = ret(xs, FAST_BARS)
        if xs[-1] <= entry_price.get(symbol, xs[-1]) * (1.0 - STOP_LOSS):
            weak.append(symbol)
        elif fast is not None and fast < 0:
            weak.append(symbol)
    if weak:
        pending = None
        forget(weak)
        return sells(state, weak)

    if pending is not None:
        wanted = pending
        pending = None
        return buy_orders(state, wanted)

    if batch["seq"] < next_rebalance:
        return []
    next_rebalance = batch["seq"] + REBALANCE_BARS

    chosen = rank()
    if not chosen:
        return sell_all(state) if state.positions else []

    book = breadth()
    wanted = [(symbol, min(TARGET_HOURLY_VOL / vol, 0.25) * book) for _, symbol, vol in chosen]
    dropped = [s for s in state.positions if s not in {symbol for symbol, _ in wanted}]
    if dropped:
        pending = wanted
        forget(dropped)
        return sells(state, dropped)
    return buy_orders(state, wanted)


def on_hello(state):
    global next_rebalance, equity_peak
    for symbol in state.symbols:
        closes[symbol] = []
    next_rebalance = max(SLOW_BARS, state.warmup_bars)
    equity_peak = state.equity


makefun_bars.run(on_batch, on_hello=on_hello)
