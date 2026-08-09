#!/usr/bin/env python3
"""
A+ Sniper Hunter — low-frequency, high-confluence crypto scalp.

Philosophy (from confluence / sniper literature):
  Wait. Score independent factors. Only fire on A+ (≥7/8).
  Smaller risk (0.5%), wider target (2.2R), liquid session only.

Scorecard (each 0/1, max 8):
  1. HTF 1H trend aligned (EMA9/21 + close vs VWAP)
  2. MTF 15m bias aligned (EMA9/21 + close vs VWAP)
  3. LTF 5m EMA9/21 aligned
  4. VWAP touch + reclaim on trigger bar
  5. Volume expansion on trigger (≥1.5× SMA20)
  6. Strong signal candle (body/range ≥0.55, direction ok)
  7. RSI(7) in sweet zone (not chase / not dead)
  8. Volatility regime: ATR% in [0.08%, 0.45%] and ADX-proxy slope alive

Risk:
  0.5% equity / trade, leverage ≤10, fee+slip modeled.
"""

from __future__ import annotations

import json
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
RISK_PCT = 0.005  # 0.5% — hunter mode
FEE_RT = 0.0008
SLIPPAGE = 0.0002
MAX_BARS_HOLD = 36  # 3h on 5m
RR = 2.2
TOUCH_PCT = 0.0010
MIN_SCORE = 7  # A+ only (of 8)
MIN_SL_PCT = 0.0012
MAX_SL_PCT = 0.0030
ATR_SL_MULT = 1.05
DAYS = 21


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
        with urllib.request.urlopen(f"{BINANCE}/api/v3/klines?{qs}", timeout=30) as resp:
            batch = json.loads(resp.read().decode())
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 1
        time.sleep(0.04)
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbb", "tbq", "ignore",
        ],
    )
    df = df.drop_duplicates("open_time").sort_values("open_time")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df.set_index("open_time")[["open", "high", "low", "close", "volume"]]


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
    day = df.index.floor("D")
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema9"] = ema(out["close"], 9)
    out["ema21"] = ema(out["close"], 21)
    out["rsi7"] = rsi(out["close"], 7)
    out["atr14"] = atr(out, 14)
    out["vwap"] = session_vwap(out)
    out["vol_sma20"] = out["volume"].rolling(20).mean()
    out["body"] = (out["close"] - out["open"]).abs()
    out["range"] = (out["high"] - out["low"]).replace(0, np.nan)
    out["body_ratio"] = out["body"] / out["range"]
    out["atr_pct"] = out["atr14"] / out["close"]
    # simple trend strength proxy: |ema9-ema21|/price
    out["ema_sep"] = (out["ema9"] - out["ema21"]).abs() / out["close"]
    bull = (out["ema9"] > out["ema21"]) & (out["close"] > out["vwap"])
    bear = (out["ema9"] < out["ema21"]) & (out["close"] < out["vwap"])
    out["bias"] = 0
    out.loc[bull, "bias"] = 1
    out.loc[bear, "bias"] = -1
    return out


def in_session(ts: pd.Timestamp) -> bool:
    return 12 <= ts.hour < 20


Side = Literal["long", "short"]


@dataclass
class Hunt:
    symbol: str
    side: Side
    grade: str
    score: int
    factors: dict
    entry_time: str
    entry: float
    stop: float
    take: float
    exit_time: str
    exit: float
    reason: str
    pnl_r: float
    pnl_usd: float
    notional: float
    bars_held: int
    risk_usd: float


def sl_pct(entry: float, atr_v: float) -> float:
    return float(min(MAX_SL_PCT, max(MIN_SL_PCT, ATR_SL_MULT * atr_v / entry)))


def score_setup(df5: pd.DataFrame, i: int, bias_1h: int, bias_15: int) -> tuple[Side | None, int, dict]:
    if not in_session(df5.index[i]):
        return None, 0, {}
    row = df5.iloc[i]
    prev = df5.iloc[i - 1]
    if bias_1h == 0 or bias_15 == 0 or bias_1h != bias_15:
        return None, 0, {}

    side: Side = "long" if bias_1h == 1 else "short"
    factors = {}

    # 1 HTF
    factors["htf_1h"] = True
    # 2 MTF
    factors["mtf_15m"] = True
    # 3 LTF EMA
    if side == "long":
        factors["ltf_ema"] = bool(row["ema9"] > row["ema21"])
    else:
        factors["ltf_ema"] = bool(row["ema9"] < row["ema21"])

    # 4 VWAP touch + reclaim
    touched = prev["low"] <= prev["vwap"] <= prev["high"] or abs(prev["close"] - prev["vwap"]) / prev["vwap"] <= TOUCH_PCT
    if side == "long":
        reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * (1 + TOUCH_PCT)
        factors["vwap_reclaim"] = bool(touched and reclaim)
    else:
        reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * (1 - TOUCH_PCT)
        factors["vwap_reclaim"] = bool(touched and reclaim)

    # 5 volume
    factors["volume"] = bool(row["vol_sma20"] and row["volume"] >= 1.5 * row["vol_sma20"])

    # 6 candle quality
    bullish = row["close"] > row["open"]
    bearish = row["close"] < row["open"]
    strong = bool(row["body_ratio"] >= 0.55)
    if side == "long":
        # prefer engulfing-ish: close > prev high or strong bull body
        engulf = row["close"] > prev["open"] and row["close"] > prev["close"] and bullish
        factors["candle"] = bool(strong and bullish and (engulf or row["close"] > prev["high"] * 0.999))
    else:
        engulf = row["close"] < prev["open"] and row["close"] < prev["close"] and bearish
        factors["candle"] = bool(strong and bearish and (engulf or row["close"] < prev["low"] * 1.001))

    # 7 RSI sweet zone
    if side == "long":
        factors["rsi"] = bool(45 <= row["rsi7"] <= 68)
    else:
        factors["rsi"] = bool(32 <= row["rsi7"] <= 55)

    # 8 volatility regime
    factors["vol_regime"] = bool(0.0008 <= row["atr_pct"] <= 0.0045 and row["ema_sep"] >= 0.00015)

    score = sum(1 for v in factors.values() if v)
    # hard gates: must have VWAP reclaim + HTF/MTF already true
    if not factors.get("vwap_reclaim"):
        return None, score, factors
    if score < MIN_SCORE:
        return None, score, factors
    return side, score, factors


def prepare_frames(df5: pd.DataFrame, df15: pd.DataFrame, df1h: pd.DataFrame):
    e5 = enrich(df5)
    e15 = enrich(df15)
    e1h = enrich(df1h)
    bias15 = e15["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    bias1h = e1h["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    e5["bias_15"] = bias15
    e5["bias_1h"] = bias1h
    return e5.dropna()


def hunt(symbol: str, df: pd.DataFrame) -> tuple[list[Hunt], dict]:
    equity = START_EQUITY
    trades: list[Hunt] = []
    i = 50
    while i < len(df) - 1:
        side, score, factors = score_setup(df, i, int(df.iloc[i]["bias_1h"]), int(df.iloc[i]["bias_15"]))
        if side is None:
            i += 1
            continue

        bar = df.iloc[i]
        entry = float(bar["close"] * (1 + SLIPPAGE / 2 if side == "long" else 1 - SLIPPAGE / 2))
        dist = sl_pct(entry, float(bar["atr14"]))
        if dist * RR < FEE_RT * 2.5:
            i += 1
            continue
        if side == "long":
            stop = entry * (1 - dist)
            take = entry * (1 + dist * RR)
        else:
            stop = entry * (1 + dist)
            take = entry * (1 - dist * RR)

        risk_usd = equity * RISK_PCT
        notional = risk_usd / dist
        if notional / LEVERAGE > equity * 0.9:
            notional = equity * 0.9 * LEVERAGE
            risk_usd = notional * dist

        exit_px = reason = exit_time = None
        bars = 0
        for j in range(i + 1, min(i + 1 + MAX_BARS_HOLD, len(df))):
            b = df.iloc[j]
            bars = j - i
            if side == "long":
                if b["low"] <= stop:
                    exit_px, reason, exit_time = stop * (1 - SLIPPAGE / 2), "sl", b.name
                    break
                if b["high"] >= take:
                    exit_px, reason, exit_time = take * (1 - SLIPPAGE / 2), "tp", b.name
                    break
            else:
                if b["high"] >= stop:
                    exit_px, reason, exit_time = stop * (1 + SLIPPAGE / 2), "sl", b.name
                    break
                if b["low"] <= take:
                    exit_px, reason, exit_time = take * (1 + SLIPPAGE / 2), "tp", b.name
                    break
        else:
            last = df.iloc[min(i + MAX_BARS_HOLD, len(df) - 1)]
            exit_px, reason, exit_time = float(last["close"]), "time", last.name
            bars = min(MAX_BARS_HOLD, len(df) - 1 - i)

        pnl_pct = ((exit_px - entry) / entry if side == "long" else (entry - exit_px) / entry) - FEE_RT
        pnl_usd = notional * pnl_pct
        equity += pnl_usd
        grade = "A+" if score >= 7 else "A"
        trades.append(
            Hunt(
                symbol=symbol,
                side=side,
                grade=grade,
                score=score,
                factors={k: bool(v) for k, v in factors.items()},
                entry_time=str(bar.name),
                entry=round(entry, 6),
                stop=round(stop, 6),
                take=round(take, 6),
                exit_time=str(exit_time),
                exit=round(exit_px, 6),
                reason=reason,
                pnl_r=round(pnl_pct / dist, 3),
                pnl_usd=round(pnl_usd, 2),
                notional=round(notional, 2),
                bars_held=bars,
                risk_usd=round(risk_usd, 2),
            )
        )
        i = i + bars + 1

    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd <= 0]
    gp = sum(t.pnl_usd for t in wins)
    gl = abs(sum(t.pnl_usd for t in losses)) or 1e-9
    eq = START_EQUITY
    peak = eq
    max_dd = 0.0
    for t in trades:
        eq += t.pnl_usd
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak if peak else 0)
    stats = {
        "trades": len(trades),
        "win_rate": round(100 * len(wins) / len(trades), 1) if trades else 0,
        "profit_factor": round(gp / gl, 2) if trades else 0,
        "net_pnl": round(equity - START_EQUITY, 2),
        "end_equity": round(equity, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "avg_r": round(float(np.mean([t.pnl_r for t in trades])), 3) if trades else 0,
        "tp": sum(1 for t in trades if t.reason == "tp"),
        "sl": sum(1 for t in trades if t.reason == "sl"),
        "time": sum(1 for t in trades if t.reason == "time"),
        "avg_score": round(float(np.mean([t.score for t in trades])), 2) if trades else 0,
    }
    return trades, stats


def main() -> None:
    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(days=DAYS)
    # warm-up history for indicators
    warm = start - pd.Timedelta(days=5)
    start_ms = int(warm.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    trade_start = start

    print("=" * 72)
    print("A+ SNIPER HUNTER — score≥7/8 · risk 0.5% · RR 2.2 · 1H+15m+5m")
    print(f"Hunt window: {start.isoformat()} → {end.isoformat()}")
    print("=" * 72)

    report = {
        "mode": "A+ Sniper Hunter",
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "params": {
            "min_score": MIN_SCORE,
            "risk_pct": RISK_PCT,
            "rr": RR,
            "leverage": LEVERAGE,
            "session_utc": "12:00-20:00",
            "fee_rt": FEE_RT,
            "slippage": SLIPPAGE,
        },
        "symbols": {},
        "all_hunts": [],
    }

    all_trades: list[Hunt] = []
    for sym in SYMBOLS:
        print(f"\nHunting {sym} ...")
        df5 = fetch_klines(sym, "5m", start_ms, end_ms)
        df15 = fetch_klines(sym, "15m", start_ms, end_ms)
        df1h = fetch_klines(sym, "1h", start_ms, end_ms)
        data = prepare_frames(df5, df15, df1h)
        data = data[data.index >= trade_start]
        trades, stats = hunt(sym, data)
        all_trades.extend(trades)
        report["symbols"][sym] = {
            "stats": stats,
            "trades": [asdict(t) for t in trades],
        }
        print(
            f"  kills={stats['trades']}  WR={stats['win_rate']}%  PF={stats['profit_factor']}  "
            f"PnL=${stats['net_pnl']}  DD={stats['max_dd_pct']}%  avgScore={stats['avg_score']}  "
            f"tp/sl/time={stats['tp']}/{stats['sl']}/{stats['time']}"
        )
        for t in trades:
            print(
                f"    [{t.grade} {t.score}/8] {t.side.upper():5} {t.entry_time}  "
                f"E={t.entry} SL={t.stop} TP={t.take} → {t.reason} R={t.pnl_r} ${t.pnl_usd}"
            )

    report["all_hunts"] = [asdict(t) for t in sorted(all_trades, key=lambda x: x.entry_time)]
    report["combined_net_pnl"] = round(sum(report["symbols"][s]["stats"]["net_pnl"] for s in SYMBOLS), 2)
    report["combined_trades"] = len(all_trades)
    report["combined_wr"] = (
        round(100 * sum(1 for t in all_trades if t.pnl_usd > 0) / len(all_trades), 1) if all_trades else 0
    )

    with open("sniper_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nCombined PnL=${report['combined_net_pnl']} on {report['combined_trades']} hunts")
    print("Wrote sniper_report.json")


if __name__ == "__main__":
    main()
