#!/usr/bin/env python3
"""Compare fee-aware scalping variants on the last 7 days."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pandas as pd

from scalp_backtest import (
    FEE_RT,
    LEVERAGE,
    MAX_BARS_HOLD,
    MAX_SL_PCT,
    MIN_SL_PCT,
    RISK_PCT,
    RR,
    SLIPPAGE,
    START_EQUITY,
    SYMBOLS,
    TOUCH_PCT,
    Trade,
    atr,
    ema,
    fetch_klines,
    prepare,
    rsi,
    session_vwap,
    sl_pct,
    summarize,
)
from datetime import datetime, timezone


def vol_ok(df: pd.DataFrame, i: int, side: str) -> bool:
    vol_ma = df["volume"].rolling(20).mean().iloc[i]
    prev_v = df["volume"].iloc[i - 1]
    cur_v = df["volume"].iloc[i]
    if not (prev_v < vol_ma * 1.05 and cur_v > vol_ma * 1.1):
        return False
    body = abs(df["close"].iloc[i] - df["open"].iloc[i])
    rng = df["high"].iloc[i] - df["low"].iloc[i]
    if rng <= 0 or body / rng < 0.45:
        return False
    return True


def in_session(ts: pd.Timestamp) -> bool:
    # UTC hours covering London + NY overlap (12–20 UTC)
    h = ts.hour
    return 12 <= h < 20


def signal(df, i, *, use_vol=False, use_session=False, rsi_lo=40, rsi_hi=68):
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    if row["bias"] == 0:
        return None
    if use_session and not in_session(df.index[i]):
        return None
    if use_vol and not vol_ok(df, i, "x"):
        return None
    if row["bias"] == 1:
        touched = prev["low"] <= prev["vwap"] <= prev["high"] or abs(prev["close"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
        reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * (1 + TOUCH_PCT)
        if touched and reclaim and row["ema9"] > row["ema21"] and rsi_lo <= row["rsi7"] <= rsi_hi:
            return "long"
    else:
        touched = prev["low"] <= prev["vwap"] <= prev["high"] or abs(prev["close"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
        reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * (1 - TOUCH_PCT)
        if touched and reclaim and row["ema9"] < row["ema21"] and (100 - rsi_hi) <= row["rsi7"] <= (100 - rsi_lo):
            return "short"
    return None


def ema_momentum_signal(df, i, use_session=False):
    """EMA9/21 cross continuation with RSI and above/below VWAP — documented alternative."""
    if use_session and not in_session(df.index[i]):
        return None
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    cross_up = prev["ema9"] <= prev["ema21"] and row["ema9"] > row["ema21"]
    cross_dn = prev["ema9"] >= prev["ema21"] and row["ema9"] < row["ema21"]
    if cross_up and row["close"] > row["vwap"] and 50 < row["rsi7"] < 72 and row["volume"] > df["volume"].rolling(20).mean().iloc[i]:
        return "long"
    if cross_dn and row["close"] < row["vwap"] and 28 < row["rsi7"] < 50 and row["volume"] > df["volume"].rolling(20).mean().iloc[i]:
        return "short"
    return None


def run_bt(df, symbol, signal_fn, rr=RR, max_hold=MAX_BARS_HOLD):
    equity = START_EQUITY
    trades = []
    i = 40
    while i < len(df) - 1:
        side = signal_fn(df, i)
        if side is None:
            i += 1
            continue
        entry_bar = df.iloc[i]
        entry = float(entry_bar["close"] * (1 + SLIPPAGE / 2 if side == "long" else 1 - SLIPPAGE / 2))
        stop_dist = sl_pct(entry, float(entry_bar["atr14"]))
        # enforce minimum edge vs fees: stop*rr should clear ~2x fee drag
        if stop_dist * rr < FEE_RT * 2.2:
            i += 1
            continue
        if side == "long":
            stop = entry * (1 - stop_dist)
            take = entry * (1 + stop_dist * rr)
        else:
            stop = entry * (1 + stop_dist)
            take = entry * (1 - stop_dist * rr)
        risk_usd = equity * RISK_PCT
        notional = risk_usd / stop_dist
        if notional / LEVERAGE > equity * 0.95:
            notional = equity * 0.95 * LEVERAGE
        exit_px = reason = exit_time = None
        bars = 0
        for j in range(i + 1, min(i + 1 + max_hold, len(df))):
            bar = df.iloc[j]
            bars = j - i
            if side == "long":
                if bar["low"] <= stop:
                    exit_px, reason, exit_time = stop * (1 - SLIPPAGE / 2), "sl", bar.name
                    break
                if bar["high"] >= take:
                    exit_px, reason, exit_time = take * (1 - SLIPPAGE / 2), "tp", bar.name
                    break
            else:
                if bar["high"] >= stop:
                    exit_px, reason, exit_time = stop * (1 + SLIPPAGE / 2), "sl", bar.name
                    break
                if bar["low"] <= take:
                    exit_px, reason, exit_time = take * (1 + SLIPPAGE / 2), "tp", bar.name
                    break
        else:
            last = df.iloc[min(i + max_hold, len(df) - 1)]
            exit_px, reason, exit_time = float(last["close"]), "time", last.name
            bars = min(max_hold, len(df) - 1 - i)
        pnl_pct = ((exit_px - entry) / entry if side == "long" else (entry - exit_px) / entry) - FEE_RT
        pnl_usd = notional * pnl_pct
        equity += pnl_usd
        trades.append(
            Trade(
                symbol=symbol,
                side=side,
                entry_time=str(entry_bar.name),
                entry=round(entry, 6),
                stop=round(stop, 6),
                take=round(take, 6),
                exit_time=str(exit_time),
                exit=round(exit_px, 6),
                reason=reason,
                pnl_pct_price=round(pnl_pct * 100, 4),
                pnl_r=round(pnl_pct / stop_dist, 3),
                pnl_usd=round(pnl_usd, 2),
                notional=round(notional, 2),
                bars_held=bars,
            )
        )
        i = i + bars + 1
    return trades, summarize(trades, equity)


def main():
    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(days=7)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)

    variants = {
        "A_base_vwap": lambda df, i: signal(df, i),
        "B_vwap_vol": lambda df, i: signal(df, i, use_vol=True),
        "C_vwap_session": lambda df, i: signal(df, i, use_session=True),
        "D_vwap_vol_session_rr25": None,  # special
        "E_ema_cross_session": lambda df, i: ema_momentum_signal(df, i, use_session=True),
    }

    results = {}
    showcases = {}

    for sym in SYMBOLS:
        print(f"Loading {sym}...")
        df5 = fetch_klines(sym, "5m", start_ms, end_ms)
        df15 = fetch_klines(sym, "15m", start_ms, end_ms)
        data = prepare(df5, df15)
        results[sym] = {}
        showcases[sym] = {}
        for name, fn in variants.items():
            if name == "D_vwap_vol_session_rr25":
                fn2 = lambda df, i: signal(df, i, use_vol=True, use_session=True)
                trades, stats = run_bt(data, sym, fn2, rr=2.5, max_hold=36)
            else:
                trades, stats = run_bt(data, sym, fn)
            results[sym][name] = stats
            # keep best/worst showcase from D or B
            if name in ("D_vwap_vol_session_rr25", "B_vwap_vol", "E_ema_cross_session"):
                wins = [t for t in trades if t.reason == "tp"][:2]
                loss = [t for t in trades if t.reason == "sl"][:1]
                showcases[sym][name] = [
                    {
                        "side": t.side,
                        "entry_time": t.entry_time,
                        "entry": t.entry,
                        "stop": t.stop,
                        "take": t.take,
                        "exit": t.exit,
                        "reason": t.reason,
                        "pnl_usd": t.pnl_usd,
                        "pnl_r": t.pnl_r,
                    }
                    for t in (wins + loss)
                ]
            print(f"  {name:28} n={stats['trades']:3} WR={stats['win_rate']:5}% PF={stats['profit_factor']:5} PnL=${stats['net_pnl']:8}")

    # pick overall best by aggregate PnL across symbols
    names = list(variants.keys())
    agg = {n: sum(results[s][n]["net_pnl"] for s in SYMBOLS) for n in names}
    best = max(agg, key=agg.get)
    print("\nAggregate PnL (3 symbols × $1000 books):")
    for n, v in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"  {n:28} ${v:8.2f}")
    print(f"\nBEST THIS WEEK: {best}")

    out = {"aggregate": agg, "best": best, "by_symbol": results, "showcase": showcases}
    with open("variant_comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote variant_comparison.json")


if __name__ == "__main__":
    main()
