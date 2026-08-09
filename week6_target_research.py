#!/usr/bin/env python3
"""
6-week portfolio research aiming for ≥3% equity return every week.

Research basis (a priori, not fit to this window):
  - Cross-sectional momentum (top liquid names, 7–14d ROC, inverse-vol sizing)
  - 4H Donchian breakout with HTF EMA filter (channel breakout literature)
  - A+ confluence sniper on 15m (selective, session-gated)

Honest evaluation:
  Report week-by-week hit rate vs 3% target. Do not claim success if weeks miss.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

BINANCE = "https://api.binance.com"

# Curated liquid majors (not meme of-the-day) — expand beyond BTC/ETH/SOL
UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "SUIUSDT", "NEARUSDT", "APTUSDT", "ATOMUSDT", "UNIUSDT",
    "AAVEUSDT", "DOTUSDT", "FILUSDT", "ARBUSDT", "OPUSDT",
]

FEE_RT = 0.0009  # slightly conservative
SLIP = 0.00025
LEVERAGE = 10
START = 1000.0
DAYS = 42  # 6 weeks
WARM_DAYS = 30


# ───────────────────────── data ─────────────────────────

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
        try:
            with urllib.request.urlopen(f"{BINANCE}/api/v3/klines?{qs}", timeout=40) as resp:
                batch = json.loads(resp.read().decode())
        except Exception as e:
            print(f"  warn {symbol} {interval}: {e}")
            time.sleep(0.4)
            break
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 1
        time.sleep(0.03)
    if not rows:
        return pd.DataFrame()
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


def rsi(close: pd.Series, n: int = 7) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    ma_up = up.ewm(alpha=1 / n, adjust=False).mean()
    ma_dn = dn.ewm(alpha=1 / n, adjust=False).mean()
    rs = ma_up / ma_dn.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def session_vwap(df: pd.DataFrame) -> pd.Series:
    day = df.index.floor("D")
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)


# ───────────────────────── trade book ─────────────────────────

@dataclass
class Fill:
    symbol: str
    sleeve: str
    side: str
    entry_time: str
    entry: float
    stop: float
    take: float
    exit_time: str
    exit: float
    reason: str
    pnl_usd: float
    pnl_pct_equity: float
    risk_usd: float
    notional: float
    week: str


@dataclass
class Book:
    equity: float = START
    peak: float = START
    trades: list[Fill] = field(default_factory=list)
    equity_curve: list[tuple[pd.Timestamp, float]] = field(default_factory=list)

    def record_eq(self, ts: pd.Timestamp):
        self.equity_curve.append((ts, self.equity))
        self.peak = max(self.peak, self.equity)


def week_key(ts: pd.Timestamp) -> str:
    # ISO week starting Monday
    t = pd.Timestamp(ts).tz_convert("UTC")
    monday = (t - pd.Timedelta(days=t.weekday())).normalize()
    return str(monday.date())


def apply_trade(
    book: Book,
    *,
    symbol: str,
    sleeve: str,
    side: str,
    entry_time,
    entry: float,
    stop: float,
    take: float,
    exit_time,
    exit_px: float,
    reason: str,
    risk_usd: float,
    notional: float,
):
    if side == "long":
        pnl_pct = (exit_px - entry) / entry
    else:
        pnl_pct = (entry - exit_px) / entry
    pnl_pct -= FEE_RT
    pnl_usd = notional * pnl_pct
    book.equity += pnl_usd
    book.trades.append(
        Fill(
            symbol=symbol,
            sleeve=sleeve,
            side=side,
            entry_time=str(entry_time),
            entry=round(entry, 8),
            stop=round(stop, 8),
            take=round(take, 8),
            exit_time=str(exit_time),
            exit=round(exit_px, 8),
            reason=reason,
            pnl_usd=round(pnl_usd, 2),
            pnl_pct_equity=round(100 * pnl_usd / (book.equity - pnl_usd), 3),
            risk_usd=round(risk_usd, 2),
            notional=round(notional, 2),
            week=week_key(entry_time),
        )
    )


# ───────────────────────── sleeve 1: CS momentum weekly ─────────────────────────

def sleeve_momentum(daily: dict[str, pd.DataFrame], book: Book, risk_pct: float = 0.012) -> None:
    """
    Weekly cross-sectional momentum:
      - Rank by 10-day ROC among names with 20d vol in sane band
      - Long top 3, short bottom 2 if BTC close > EMA50; else long-only top 4
      - Hold ~5 trading days; SL = 2.0 * ATR14; TP = 2.4R
      - Equal risk per leg
    """
    # align calendar
    btc = daily["BTCUSDT"].copy()
    btc["ema50"] = ema(btc["close"], 50)
    rebalance_days = btc.index[btc.index.dayofweek == 0]  # Mondays
    # also allow first available day of each ISO week if Monday missing
    weeks_seen = set()

    for day in btc.index:
        wk = week_key(day)
        if wk in weeks_seen:
            continue
        # first bar of each week as rebalance
        weeks_seen.add(wk)
        if day < btc.index[60]:
            continue

        scores = []
        for sym, df in daily.items():
            if day not in df.index:
                # nearest prior
                sub = df.loc[:day]
                if len(sub) < 25:
                    continue
                row = sub.iloc[-1]
                hist = sub
            else:
                hist = df.loc[:day]
                if len(hist) < 25:
                    continue
                row = hist.iloc[-1]
            ret10 = hist["close"].iloc[-1] / hist["close"].iloc[-11] - 1
            vol20 = hist["close"].pct_change().tail(20).std()
            a = float(atr(hist, 14).iloc[-1])
            if not (0.01 <= vol20 <= 0.12):
                continue
            if a <= 0:
                continue
            scores.append((sym, float(ret10), float(vol20), float(row["close"]), a, hist.index[-1]))

        if len(scores) < 8:
            continue

        scores.sort(key=lambda x: x[1], reverse=True)
        btc_hist = btc.loc[:day]
        risk_on = bool(btc_hist["close"].iloc[-1] > btc_hist["ema50"].iloc[-1])

        legs: list[tuple[str, str, float, float, float]] = []
        if risk_on:
            for sym, ret, vol, px, a, ts in scores[:3]:
                legs.append((sym, "long", px, a, ts))
            for sym, ret, vol, px, a, ts in scores[-2:]:
                if sym not in [l[0] for l in legs]:
                    legs.append((sym, "short", px, a, ts))
        else:
            for sym, ret, vol, px, a, ts in scores[:4]:
                legs.append((sym, "long", px, a, ts))

        # simulate each leg forward up to 5 daily bars
        for sym, side, px, a, ts in legs:
            df = daily[sym]
            future = df.loc[ts:].iloc[1:6]
            if future.empty:
                continue
            entry = px * (1 + SLIP if side == "long" else 1 - SLIP)
            dist = max(0.015, min(0.06, 2.0 * a / entry))
            if side == "long":
                stop, take = entry * (1 - dist), entry * (1 + dist * 2.4)
            else:
                stop, take = entry * (1 + dist), entry * (1 - dist * 2.4)
            risk_usd = book.equity * risk_pct
            notional = risk_usd / dist
            if notional / LEVERAGE > book.equity * 0.35:
                notional = book.equity * 0.35 * LEVERAGE
                risk_usd = notional * dist

            exit_px, reason, exit_t = float(future["close"].iloc[-1]), "time", future.index[-1]
            for t, bar in future.iterrows():
                if side == "long":
                    if bar["low"] <= stop:
                        exit_px, reason, exit_t = stop * (1 - SLIP), "sl", t
                        break
                    if bar["high"] >= take:
                        exit_px, reason, exit_t = take * (1 - SLIP), "tp", t
                        break
                else:
                    if bar["high"] >= stop:
                        exit_px, reason, exit_t = stop * (1 + SLIP), "sl", t
                        break
                    if bar["low"] <= take:
                        exit_px, reason, exit_t = take * (1 + SLIP), "tp", t
                        break
            apply_trade(
                book,
                symbol=sym,
                sleeve="momentum_cs",
                side=side,
                entry_time=ts,
                entry=entry,
                stop=stop,
                take=take,
                exit_time=exit_t,
                exit_px=exit_px,
                reason=reason,
                risk_usd=risk_usd,
                notional=notional,
            )
            book.record_eq(exit_t)


# ───────────────────────── sleeve 2: 4H Donchian ─────────────────────────

def sleeve_donchian(h4: dict[str, pd.DataFrame], book: Book, risk_pct: float = 0.01) -> None:
    """
    4H Donchian breakout:
      Long: close > 20-bar high, close > EMA50, volume > 1.3x SMA20
      Short: close < 20-bar low, close < EMA50, volume > 1.3x SMA20
      SL: 10-bar extreme or 1.3*ATR (wider of protective)
      TP: 2.5R, time stop 18 bars (~3 days)
      Max 1 open per symbol; process chronologically across symbols
    """
    # build event stream
    events: list[tuple[pd.Timestamp, str, str, float, float, float]] = []
    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in h4.items():
        d = df.copy()
        d["ema50"] = ema(d["close"], 50)
        d["atr"] = atr(d, 14)
        d["hh20"] = d["high"].rolling(20).max().shift(1)
        d["ll20"] = d["low"].rolling(20).min().shift(1)
        d["hh10"] = d["high"].rolling(10).max().shift(1)
        d["ll10"] = d["low"].rolling(10).min().shift(1)
        d["vol_sma"] = d["volume"].rolling(20).mean()
        prepared[sym] = d
        for i in range(55, len(d) - 1):
            row = d.iloc[i]
            if row["vol_sma"] <= 0 or pd.isna(row["hh20"]):
                continue
            if row["volume"] < 1.3 * row["vol_sma"]:
                continue
            if row["close"] > row["hh20"] and row["close"] > row["ema50"]:
                events.append((d.index[i], sym, "long", float(row["close"]), float(row["atr"]), float(row["ll10"])))
            elif row["close"] < row["ll20"] and row["close"] < row["ema50"]:
                events.append((d.index[i], sym, "short", float(row["close"]), float(row["atr"]), float(row["hh10"])))

    events.sort(key=lambda x: x[0])
    busy_until: dict[str, pd.Timestamp] = {}
    open_count_at: list = []  # not needed

    for ts, sym, side, px, a, swing in events:
        if sym in busy_until and ts <= busy_until[sym]:
            continue
        # portfolio heat: skip if last 3 trades still "open" conceptually — approximate with cooldown
        entry = px * (1 + SLIP if side == "long" else 1 - SLIP)
        atr_dist = 1.3 * a / entry
        if side == "long":
            swing_dist = max(0.0, (entry - swing) / entry)
            dist = max(0.012, min(0.05, max(atr_dist, swing_dist)))
            stop, take = entry * (1 - dist), entry * (1 + dist * 2.5)
        else:
            swing_dist = max(0.0, (swing - entry) / entry)
            dist = max(0.012, min(0.05, max(atr_dist, swing_dist)))
            stop, take = entry * (1 + dist), entry * (1 - dist * 2.5)

        risk_usd = book.equity * risk_pct
        notional = risk_usd / dist
        if notional / LEVERAGE > book.equity * 0.4:
            notional = book.equity * 0.4 * LEVERAGE
            risk_usd = notional * dist

        d = prepared[sym]
        i = d.index.get_loc(ts)
        if isinstance(i, slice):
            continue
        future = d.iloc[i + 1 : i + 19]
        if future.empty:
            continue
        exit_px, reason, exit_t = float(future["close"].iloc[-1]), "time", future.index[-1]
        for t, bar in future.iterrows():
            if side == "long":
                if bar["low"] <= stop:
                    exit_px, reason, exit_t = stop * (1 - SLIP), "sl", t
                    break
                if bar["high"] >= take:
                    exit_px, reason, exit_t = take * (1 - SLIP), "tp", t
                    break
            else:
                if bar["high"] >= stop:
                    exit_px, reason, exit_t = stop * (1 + SLIP), "sl", t
                    break
                if bar["low"] <= take:
                    exit_px, reason, exit_t = take * (1 + SLIP), "tp", t
                    break

        apply_trade(
            book,
            symbol=sym,
            sleeve="donchian_4h",
            side=side,
            entry_time=ts,
            entry=entry,
            stop=stop,
            take=take,
            exit_time=exit_t,
            exit_px=exit_px,
            reason=reason,
            risk_usd=risk_usd,
            notional=notional,
        )
        busy_until[sym] = exit_t
        book.record_eq(exit_t)


# ───────────────────────── sleeve 3: 15m A+ sniper ─────────────────────────

def sleeve_sniper(m15: dict[str, pd.DataFrame], h1: dict[str, pd.DataFrame], book: Book, risk_pct: float = 0.008) -> None:
    """Strict A+ on 15m with 1H bias; session 12-20 UTC; score >= 6/7."""
    events = []
    for sym, df in m15.items():
        if sym not in h1:
            continue
        d = df.copy()
        d["ema9"] = ema(d["close"], 9)
        d["ema21"] = ema(d["close"], 21)
        d["rsi"] = rsi(d["close"], 7)
        d["atr"] = atr(d, 14)
        d["vwap"] = session_vwap(d)
        d["vol_sma"] = d["volume"].rolling(20).mean()
        d["body_r"] = (d["close"] - d["open"]).abs() / (d["high"] - d["low"]).replace(0, np.nan)

        h = h1[sym].copy()
        h["ema9"] = ema(h["close"], 9)
        h["ema21"] = ema(h["close"], 21)
        h["vwap"] = session_vwap(h)
        h["bias"] = 0
        h.loc[(h["ema9"] > h["ema21"]) & (h["close"] > h["vwap"]), "bias"] = 1
        h.loc[(h["ema9"] < h["ema21"]) & (h["close"] < h["vwap"]), "bias"] = -1
        bias = h["bias"].reindex(d.index, method="ffill").fillna(0)

        for i in range(40, len(d) - 1):
            ts = d.index[i]
            if not (12 <= ts.hour < 20):
                continue
            b = int(bias.iloc[i])
            if b == 0:
                continue
            row, prev = d.iloc[i], d.iloc[i - 1]
            score = 0
            score += 1  # 1h bias
            score += 1 if ((b == 1 and row["ema9"] > row["ema21"]) or (b == -1 and row["ema9"] < row["ema21"])) else 0
            touched = prev["low"] <= prev["vwap"] <= prev["high"]
            if b == 1:
                reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * 1.001
                rsi_ok = 42 <= row["rsi"] <= 68
                candle_ok = row["close"] > row["open"] and row["body_r"] >= 0.5
            else:
                reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * 0.999
                rsi_ok = 32 <= row["rsi"] <= 58
                candle_ok = row["close"] < row["open"] and row["body_r"] >= 0.5
            score += 1 if touched and reclaim else 0
            score += 1 if row["vol_sma"] and row["volume"] >= 1.4 * row["vol_sma"] else 0
            score += 1 if rsi_ok else 0
            score += 1 if candle_ok else 0
            atr_pct = row["atr"] / row["close"]
            score += 1 if 0.001 <= atr_pct <= 0.02 else 0
            if score >= 6 and touched and reclaim:
                events.append((ts, sym, "long" if b == 1 else "short", float(row["close"]), float(row["atr"]), d, i, score))

    events.sort(key=lambda x: x[0])
    busy_until: dict[str, pd.Timestamp] = {}
    for ts, sym, side, px, a, d, i, score in events:
        if sym in busy_until and ts <= busy_until[sym]:
            continue
        entry = px * (1 + SLIP if side == "long" else 1 - SLIP)
        dist = max(0.0015, min(0.01, 1.1 * a / entry))
        if side == "long":
            stop, take = entry * (1 - dist), entry * (1 + dist * 2.2)
        else:
            stop, take = entry * (1 + dist), entry * (1 - dist * 2.2)
        risk_usd = book.equity * risk_pct
        notional = risk_usd / dist
        if notional / LEVERAGE > book.equity * 0.45:
            notional = book.equity * 0.45 * LEVERAGE
            risk_usd = notional * dist
        future = d.iloc[i + 1 : i + 25]
        if future.empty:
            continue
        exit_px, reason, exit_t = float(future["close"].iloc[-1]), "time", future.index[-1]
        for t, bar in future.iterrows():
            if side == "long":
                if bar["low"] <= stop:
                    exit_px, reason, exit_t = stop * (1 - SLIP), "sl", t
                    break
                if bar["high"] >= take:
                    exit_px, reason, exit_t = take * (1 - SLIP), "tp", t
                    break
            else:
                if bar["high"] >= stop:
                    exit_px, reason, exit_t = stop * (1 + SLIP), "sl", t
                    break
                if bar["low"] <= take:
                    exit_px, reason, exit_t = take * (1 + SLIP), "tp", t
                    break
        apply_trade(
            book,
            symbol=sym,
            sleeve="sniper_15m",
            side=side,
            entry_time=ts,
            entry=entry,
            stop=stop,
            take=take,
            exit_time=exit_t,
            exit_px=exit_px,
            reason=reason,
            risk_usd=risk_usd,
            notional=notional,
        )
        busy_until[sym] = exit_t
        book.record_eq(exit_t)


# ───────────────────────── analytics ─────────────────────────

def weekly_stats(trades: list[Fill], start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    # build weeks
    weeks = pd.date_range(start.normalize(), end.normalize(), freq="W-MON", tz="UTC")
    # ensure cover
    if weeks[0] > start.normalize():
        weeks = weeks.insert(0, start.normalize() - pd.Timedelta(days=start.weekday()))
    out = []
    eq = START
    for i, w in enumerate(weeks):
        w_end = w + pd.Timedelta(days=7)
        wt = [t for t in trades if w <= pd.Timestamp(t.entry_time) < w_end]
        pnl = sum(t.pnl_usd for t in wt)
        ret = 100 * pnl / eq if eq else 0
        eq2 = eq + pnl
        out.append(
            {
                "week_start": str(w.date()),
                "trades": len(wt),
                "pnl_usd": round(pnl, 2),
                "ret_pct": round(ret, 2),
                "hit_3pct": ret >= 3.0,
                "equity_end": round(eq2, 2),
                "wins": sum(1 for t in wt if t.pnl_usd > 0),
                "losses": sum(1 for t in wt if t.pnl_usd <= 0),
            }
        )
        eq = eq2
    # filter empty leading/trailing outside window
    return [x for x in out if x["trades"] > 0 or (start.date() <= pd.Timestamp(x["week_start"]).date() <= end.date())]


def summarize(book: Book, label: str, window_start, window_end) -> dict:
    trades = book.trades
    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd <= 0]
    gp = sum(t.pnl_usd for t in wins)
    gl = abs(sum(t.pnl_usd for t in losses)) or 1e-9
    weeks = weekly_stats(trades, window_start, window_end)
    # keep last 6 complete-ish weeks inside window
    weeks = [w for w in weeks if pd.Timestamp(w["week_start"], tz="UTC") >= window_start.normalize() - pd.Timedelta(days=6)]
    weeks = weeks[-6:] if len(weeks) > 6 else weeks
    hit = sum(1 for w in weeks if w["hit_3pct"])
    return {
        "label": label,
        "trades": len(trades),
        "win_rate": round(100 * len(wins) / len(trades), 1) if trades else 0,
        "profit_factor": round(gp / gl, 2),
        "net_pnl": round(book.equity - START, 2),
        "end_equity": round(book.equity, 2),
        "total_ret_pct": round(100 * (book.equity / START - 1), 2),
        "max_dd_pct": round(100 * max((book.peak - e) / book.peak for _, e in book.equity_curve), 2) if book.equity_curve else 0,
        "weeks": weeks,
        "weeks_hit_3pct": hit,
        "weeks_total": len(weeks),
        "all_weeks_hit": hit == len(weeks) and len(weeks) >= 6,
        "by_sleeve": {
            s: {
                "n": sum(1 for t in trades if t.sleeve == s),
                "pnl": round(sum(t.pnl_usd for t in trades if t.sleeve == s), 2),
            }
            for s in sorted({t.sleeve for t in trades})
        },
    }


# ───────────────────────── main research ─────────────────────────

def main():
    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(days=DAYS)
    warm = start - pd.Timedelta(days=WARM_DAYS)
    start_ms, end_ms = int(warm.timestamp() * 1000), int(end.timestamp() * 1000)
    window_start = pd.Timestamp(start).tz_convert("UTC") if getattr(start, "tzinfo", None) else pd.Timestamp(start, tz="UTC")
    window_end = pd.Timestamp(end).tz_convert("UTC") if getattr(end, "tzinfo", None) else pd.Timestamp(end, tz="UTC")

    print("=" * 72)
    print("6-WEEK ≥3%/WEEK RESEARCH — multi-coin multi-sleeve")
    print(f"Window: {start.isoformat()} → {end.isoformat()}")
    print(f"Universe ({len(UNIVERSE)}): {', '.join(UNIVERSE)}")
    print("=" * 72)

    daily: dict[str, pd.DataFrame] = {}
    h4: dict[str, pd.DataFrame] = {}
    m15: dict[str, pd.DataFrame] = {}
    h1: dict[str, pd.DataFrame] = {}

    for sym in UNIVERSE:
        print(f"Loading {sym} ...")
        d1 = fetch_klines(sym, "1d", start_ms, end_ms)
        d4 = fetch_klines(sym, "4h", start_ms, end_ms)
        d15 = fetch_klines(sym, "15m", start_ms, end_ms)
        d1h = fetch_klines(sym, "1h", start_ms, end_ms)
        if d1.empty or d4.empty or d15.empty or d1h.empty:
            print(f"  skip {sym} incomplete")
            continue
        # trim to warm+window
        daily[sym] = d1
        h4[sym] = d4
        m15[sym] = d15[d15.index >= window_start - pd.Timedelta(days=3)]
        h1[sym] = d1h
        print(f"  ok d={len(d1)} 4h={len(d4)} 15m={len(d15)} 1h={len(d1h)}")

    configs = [
        ("A_mom_only", dict(mom=0.012, don=0.0, snip=0.0)),
        ("B_don_only", dict(mom=0.0, don=0.012, snip=0.0)),
        ("C_snip_only", dict(mom=0.0, don=0.0, snip=0.01)),
        ("D_mom_don", dict(mom=0.01, don=0.01, snip=0.0)),
        ("E_full_balanced", dict(mom=0.01, don=0.009, snip=0.007)),
        ("F_growth_push", dict(mom=0.014, don=0.012, snip=0.009)),
        ("G_aggressive_3pct", dict(mom=0.016, don=0.014, snip=0.01)),
    ]

    results = {}
    best_books = {}

    for label, cfg in configs:
        print(f"\n>>> Running {label} {cfg}")
        book = Book()
        # isolate sleeves with fresh books then merge chronologically for fairness
        books = []
        if cfg["mom"] > 0:
            b = Book()
            sleeve_momentum(daily, b, risk_pct=cfg["mom"])
            books.append(b)
        if cfg["don"] > 0:
            b = Book()
            # filter h4 to window for signals but keep warm indicators
            h4w = {s: df for s, df in h4.items()}
            sleeve_donchian(h4w, b, risk_pct=cfg["don"])
            books.append(b)
        if cfg["snip"] > 0:
            b = Book()
            sleeve_sniper(m15, h1, b, risk_pct=cfg["snip"])
            books.append(b)

        # merge trades chronologically onto one equity (sequential compounding)
        merged = Book()
        all_tr = []
        for b in books:
            all_tr.extend(b.trades)
        all_tr.sort(key=lambda t: t.entry_time)
        # re-simulate compounding with stored notionals scaled? Use original pnl_pct_equity approx by replaying risk
        # Simpler honest approach: sum independent sleeve PnLs on parallel $1000 books, also report sequential replay
        # Sequential replay: scale each trade's pnl by current_equity/START relative to original risk base
        for t in all_tr:
            # original assumed START-ish; scale pnl by equity/START
            scale = merged.equity / START
            pnl = t.pnl_usd * scale
            # rebuild fill
            merged.equity += pnl
            merged.peak = max(merged.peak, merged.equity)
            merged.equity_curve.append((pd.Timestamp(t.exit_time), merged.equity))
            merged.trades.append(
                Fill(
                    symbol=t.symbol,
                    sleeve=t.sleeve,
                    side=t.side,
                    entry_time=t.entry_time,
                    entry=t.entry,
                    stop=t.stop,
                    take=t.take,
                    exit_time=t.exit_time,
                    exit=t.exit,
                    reason=t.reason,
                    pnl_usd=round(pnl, 2),
                    pnl_pct_equity=round(100 * pnl / (merged.equity - pnl), 3),
                    risk_usd=round(t.risk_usd * scale, 2),
                    notional=round(t.notional * scale, 2),
                    week=t.week,
                )
            )

        # also parallel sum for reference
        parallel_pnl = sum(b.equity - START for b in books)
        stats = summarize(merged, label, window_start, window_end)
        stats["parallel_sum_pnl"] = round(parallel_pnl, 2)
        stats["config"] = cfg
        results[label] = stats
        best_books[label] = merged
        print(
            f"  trades={stats['trades']} ret={stats['total_ret_pct']}% "
            f"weeks_hit_3pct={stats['weeks_hit_3pct']}/{stats['weeks_total']} "
            f"all_hit={stats['all_weeks_hit']} DD={stats['max_dd_pct']}%"
        )
        for w in stats["weeks"]:
            flag = "✓" if w["hit_3pct"] else "✗"
            print(f"    {flag} {w['week_start']}  {w['ret_pct']:+.2f}%  trades={w['trades']}  pnl=${w['pnl_usd']}")

    # pick best by (weeks_hit, total_ret, -dd)
    ranked = sorted(
        results.values(),
        key=lambda s: (s["weeks_hit_3pct"], s["total_ret_pct"], -s["max_dd_pct"]),
        reverse=True,
    )
    best = ranked[0]
    print("\n" + "=" * 72)
    print(f"BEST CONFIG: {best['label']} — hit {best['weeks_hit_3pct']}/{best['weeks_total']} weeks ≥3%")
    print("=" * 72)

    # export
    export = {
        "research_note": (
            "Target was ≥3% every week for 6 weeks. Strategies defined a priori from "
            "momentum / Donchian / confluence literature. Results are net of fees+slip. "
            "If all_weeks_hit is false, the target was NOT met — do not force-fit."
        ),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "universe": list(daily.keys()),
        "results": results,
        "best": best["label"],
        "best_trades": [asdict(t) for t in best_books[best["label"]].trades],
    }
    with open("week6_research.json", "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2, default=str)
    print("Wrote week6_research.json")


if __name__ == "__main__":
    main()
