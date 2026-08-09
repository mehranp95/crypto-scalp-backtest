#!/usr/bin/env python3
"""
VWAP Pullback Scalp — trend-filtered crypto futures backtest.

Strategy (consensus from 2025–2026 scalping research):
  Bias:  15m EMA9/EMA21 + session VWAP
  Entry: 5m pullback to VWAP + reclaim candle in bias direction
  Exit:  ATR stop, 1.8R take-profit, time stop
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd

BINANCE = "https://api.binance.com"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
LEVERAGE = 10
START_EQUITY = 1000.0
RISK_PCT = 0.01  # 1% account risk per trade
FEE_RT = 0.0008  # round-trip taker ~0.04%*2
SLIPPAGE = 0.0002  # 0.02% total adverse
MAX_BARS_HOLD = 24  # 2h on 5m
RR = 1.8
TOUCH_PCT = 0.0008  # within 0.08% of VWAP counts as touch
ATR_SL_MULT = 1.0
MIN_SL_PCT = 0.0012  # 0.12% floor
MAX_SL_PCT = 0.0035  # 0.35% cap (keeps 10x sane)


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        qs = urllib.parse.urlencode(
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        url = f"{BINANCE}/api/v3/klines?{qs}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            batch = json.loads(resp.read().decode())
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 1
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "qav",
            "trades",
            "tbb",
            "tbq",
            "ignore",
        ],
    )
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("open_time")
    return df[["open", "high", "low", "close", "volume"]]


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 7) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    ma_up = up.ewm(alpha=1 / n, adjust=False).mean()
    ma_dn = dn.ewm(alpha=1 / n, adjust=False).mean()
    rs = ma_up / ma_dn.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev).abs(),
            (df["low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """UTC-day VWAP (crypto 24/7 session reset)."""
    day = df.index.floor("D")
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)


def prepare(df5: pd.DataFrame, df15: pd.DataFrame) -> pd.DataFrame:
    out = df5.copy()
    out["ema9"] = ema(out["close"], 9)
    out["ema21"] = ema(out["close"], 21)
    out["rsi7"] = rsi(out["close"], 7)
    out["atr14"] = atr(out, 14)
    out["vwap"] = session_vwap(out)

    b = df15.copy()
    b["ema9"] = ema(b["close"], 9)
    b["ema21"] = ema(b["close"], 21)
    b["vwap"] = session_vwap(b)
    b["bias"] = 0
    b.loc[(b["ema9"] > b["ema21"]) & (b["close"] > b["vwap"]), "bias"] = 1
    b.loc[(b["ema9"] < b["ema21"]) & (b["close"] < b["vwap"]), "bias"] = -1
    bias = b["bias"].reindex(out.index, method="ffill").fillna(0).astype(int)
    out["bias"] = bias
    return out.dropna()


Side = Literal["long", "short"]


@dataclass
class Trade:
    symbol: str
    side: Side
    entry_time: str
    entry: float
    stop: float
    take: float
    exit_time: str
    exit: float
    reason: str
    pnl_pct_price: float
    pnl_r: float
    pnl_usd: float
    notional: float
    bars_held: int


def sl_pct(entry: float, atr_v: float) -> float:
    raw = (ATR_SL_MULT * atr_v) / entry
    return float(min(MAX_SL_PCT, max(MIN_SL_PCT, raw)))


def in_liquid_session(ts: pd.Timestamp) -> bool:
    """London + NY overlap in UTC — cuts fee-dead Asian chop."""
    return 12 <= ts.hour < 20


def signal_at(i: int, df: pd.DataFrame) -> Side | None:
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    if row["bias"] == 0:
        return None
    if not in_liquid_session(df.index[i]):
        return None
    # need prior bar near VWAP, current reclaim
    near_prev = abs(prev["close"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
    near_low = abs(prev["low"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
    near_high = abs(prev["high"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
    if row["bias"] == 1:
        touched = near_prev or near_low or (prev["low"] <= prev["vwap"] <= prev["high"])
        reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * (1 + TOUCH_PCT)
        trend = row["ema9"] > row["ema21"]
        mom = 40 <= row["rsi7"] <= 68
        if touched and reclaim and trend and mom:
            return "long"
    else:
        touched = near_prev or near_high or (prev["low"] <= prev["vwap"] <= prev["high"])
        reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * (1 - TOUCH_PCT)
        trend = row["ema9"] < row["ema21"]
        mom = 32 <= row["rsi7"] <= 60
        if touched and reclaim and trend and mom:
            return "short"
    return None


def backtest(symbol: str, df: pd.DataFrame) -> tuple[list[Trade], dict]:
    equity = START_EQUITY
    trades: list[Trade] = []
    i = 40
    while i < len(df) - 1:
        side = signal_at(i, df)
        if side is None:
            i += 1
            continue
        entry_bar = df.iloc[i]
        entry = float(entry_bar["close"] * (1 + SLIPPAGE / 2 if side == "long" else 1 - SLIPPAGE / 2))
        stop_dist = sl_pct(entry, float(entry_bar["atr14"]))
        if side == "long":
            stop = entry * (1 - stop_dist)
            take = entry * (1 + stop_dist * RR)
        else:
            stop = entry * (1 + stop_dist)
            take = entry * (1 - stop_dist * RR)

        risk_usd = equity * RISK_PCT
        notional = risk_usd / stop_dist
        margin = notional / LEVERAGE
        if margin > equity * 0.95:
            notional = equity * 0.95 * LEVERAGE
            risk_usd = notional * stop_dist

        exit_px = None
        exit_time = None
        reason = "time"
        bars = 0
        for j in range(i + 1, min(i + 1 + MAX_BARS_HOLD, len(df))):
            bar = df.iloc[j]
            bars = j - i
            if side == "long":
                if bar["low"] <= stop:
                    exit_px = stop * (1 - SLIPPAGE / 2)
                    reason = "sl"
                    exit_time = bar.name
                    break
                if bar["high"] >= take:
                    exit_px = take * (1 - SLIPPAGE / 2)
                    reason = "tp"
                    exit_time = bar.name
                    break
            else:
                if bar["high"] >= stop:
                    exit_px = stop * (1 + SLIPPAGE / 2)
                    reason = "sl"
                    exit_time = bar.name
                    break
                if bar["low"] <= take:
                    exit_px = take * (1 + SLIPPAGE / 2)
                    reason = "tp"
                    exit_time = bar.name
                    break
        else:
            last = df.iloc[min(i + MAX_BARS_HOLD, len(df) - 1)]
            exit_px = float(last["close"])
            exit_time = last.name
            bars = min(MAX_BARS_HOLD, len(df) - 1 - i)

        assert exit_px is not None and exit_time is not None
        if side == "long":
            pnl_pct = (exit_px - entry) / entry
        else:
            pnl_pct = (entry - exit_px) / entry
        pnl_pct -= FEE_RT  # fees on notional ≈ drag on price return
        pnl_usd = notional * pnl_pct
        pnl_r = pnl_pct / stop_dist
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
                pnl_r=round(pnl_r, 3),
                pnl_usd=round(pnl_usd, 2),
                notional=round(notional, 2),
                bars_held=bars,
            )
        )
        i = i + bars + 1  # no overlapping positions
    stats = summarize(trades, equity)
    return trades, stats


def summarize(trades: list[Trade], end_equity: float) -> dict:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "net_pnl": 0,
            "end_equity": START_EQUITY,
            "max_dd_pct": 0,
            "avg_r": 0,
            "tp": 0,
            "sl": 0,
            "time": 0,
        }
    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd <= 0]
    gp = sum(t.pnl_usd for t in wins)
    gl = abs(sum(t.pnl_usd for t in losses))
    eq = START_EQUITY
    peak = eq
    max_dd = 0.0
    for t in trades:
        eq += t.pnl_usd
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak if peak else 0)
    return {
        "trades": len(trades),
        "win_rate": round(100 * len(wins) / len(trades), 1),
        "profit_factor": round(gp / gl, 2) if gl > 0 else float("inf"),
        "net_pnl": round(end_equity - START_EQUITY, 2),
        "end_equity": round(end_equity, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "avg_r": round(float(np.mean([t.pnl_r for t in trades])), 3),
        "tp": sum(1 for t in trades if t.reason == "tp"),
        "sl": sum(1 for t in trades if t.reason == "sl"),
        "time": sum(1 for t in trades if t.reason == "time"),
    }


def pick_showcase(trades: list[Trade], n: int = 6) -> list[Trade]:
    """Prefer a mix of TP wins and instructive losses from recent week."""
    tps = [t for t in trades if t.reason == "tp"]
    sls = [t for t in trades if t.reason == "sl"]
    times = [t for t in trades if t.reason == "time"]
    out: list[Trade] = []
    for bucket in (tps, sls, times):
        for t in bucket[: max(1, n // 3)]:
            if t not in out:
                out.append(t)
    # fill with largest |pnl|
    rest = sorted(trades, key=lambda t: abs(t.pnl_usd), reverse=True)
    for t in rest:
        if t not in out:
            out.append(t)
        if len(out) >= n:
            break
    return out[:n]


def main() -> None:
    end = datetime.now(timezone.utc)
    # last 7 days
    start = end - pd.Timedelta(days=7)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    print("=" * 72)
    print("VWAP PULLBACK SCALP — 5m entry / 15m bias / 12–20 UTC session | leverage ≤10x")
    print(f"Window (UTC): {start.isoformat()} → {end.isoformat()}")
    print(f"Costs: fee RT {FEE_RT*100:.2f}% + slip {SLIPPAGE*100:.2f}% | risk {RISK_PCT*100:.0f}%/trade")
    print("=" * 72)

    all_trades: list[Trade] = []
    report: dict = {"window": {"start": start.isoformat(), "end": end.isoformat()}, "symbols": {}}

    for sym in SYMBOLS:
        print(f"\nFetching {sym} ...")
        df5 = fetch_klines(sym, "5m", start_ms, end_ms)
        df15 = fetch_klines(sym, "15m", start_ms, end_ms)
        if df5.empty or df15.empty:
            print(f"  no data for {sym}")
            continue
        data = prepare(df5, df15)
        trades, stats = backtest(sym, data)
        all_trades.extend(trades)
        report["symbols"][sym] = {"stats": stats, "showcase": [asdict(t) for t in pick_showcase(trades)]}
        print(
            f"  trades={stats['trades']}  WR={stats['win_rate']}%  "
            f"PF={stats['profit_factor']}  PnL=${stats['net_pnl']}  "
            f"DD={stats['max_dd_pct']}%  exits tp/sl/time={stats['tp']}/{stats['sl']}/{stats['time']}"
        )

    # combined equity curve if traded sequentially per symbol already; report portfolio as sum of symbol nets
    combined_pnl = sum(report["symbols"][s]["stats"]["net_pnl"] for s in report["symbols"])
    report["combined_net_pnl_if_each_1000"] = combined_pnl
    report["rules"] = {
        "name": "VWAP Pullback Scalp (trend-filtered)",
        "bias_tf": "15m",
        "entry_tf": "5m",
        "long_bias": "EMA9>EMA21 AND close>VWAP on 15m",
        "short_bias": "EMA9<EMA21 AND close<VWAP on 15m",
        "session_filter": "only 12:00–20:00 UTC (London+NY)",
        "long_entry": "prior 5m touches VWAP; current closes back above VWAP; EMA9>EMA21; RSI7 in [40,68]",
        "short_entry": "prior 5m touches VWAP; current closes back below VWAP; EMA9<EMA21; RSI7 in [32,60]",
        "stop": f"max({MIN_SL_PCT*100:.2f}%, min({MAX_SL_PCT*100:.2f}%, {ATR_SL_MULT}*ATR14/price))",
        "take_profit": f"{RR} × stop distance",
        "time_stop": f"{MAX_BARS_HOLD} bars ({MAX_BARS_HOLD*5} minutes)",
        "leverage_cap": LEVERAGE,
        "risk_per_trade": f"{RISK_PCT*100:.0f}% equity",
        "position": "notional = risk_usd / stop_pct; margin = notional / leverage",
    }

    out_path = "backtest_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {out_path}")

    print("\n" + "=" * 72)
    print("SHOWCASE TRADES (entry / SL / TP explicit)")
    print("=" * 72)
    for sym in SYMBOLS:
        block = report["symbols"].get(sym)
        if not block:
            continue
        print(f"\n### {sym}")
        for t in block["showcase"]:
            print(
                f"  {t['side'].upper():5} {t['entry_time']}\n"
                f"    ENTRY={t['entry']}  SL={t['stop']}  TP={t['take']}\n"
                f"    EXIT={t['exit']} ({t['reason']})  bars={t['bars_held']}  "
                f"R={t['pnl_r']}  PnL=${t['pnl_usd']}  notional=${t['notional']}"
            )


if __name__ == "__main__":
    main()
