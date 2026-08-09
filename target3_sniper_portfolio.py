#!/usr/bin/env python3
"""
Selective multi-coin A+ portfolio aimed at weekly +3% — with honesty gates.

Design (from prior research in this repo + confluence literature):
  - Overtrading Donchian/loose sniper LOST money over 6 weeks
  - Tight A+ sniper on majors was the only positive sleeve historically
  - Expand universe to 20 liquid majors, keep score≥7, session filter
  - Risk 1.0–1.5% per hunt; max 2 concurrent symbols
  - Daily circuit −2.5R; weekly profit LOCK at +3.2% (stop hunting that week)
  - Weekly loss halt at −4%

Reports whether every week hit ≥3%. If not, states best achievable.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

BINANCE = "https://api.binance.com"
UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "SUIUSDT", "NEARUSDT", "APTUSDT", "ATOMUSDT", "UNIUSDT",
    "AAVEUSDT", "DOTUSDT", "FILUSDT", "ARBUSDT", "OPUSDT",
]
FEE_RT = 0.00085
SLIP = 0.0002
LEVERAGE = 10
START = 1000.0
MIN_SCORE = 7
RR = 2.2
DAYS = 42


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        qs = urllib.parse.urlencode(
            dict(symbol=symbol, interval=interval, startTime=cursor, endTime=end_ms, limit=1000)
        )
        with urllib.request.urlopen(f"{BINANCE}/api/v3/klines?{qs}", timeout=40) as resp:
            batch = json.loads(resp.read().decode())
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 1
        time.sleep(0.025)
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


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close, n=7):
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ma_up = up.ewm(alpha=1 / n, adjust=False).mean()
    ma_dn = dn.ewm(alpha=1 / n, adjust=False).mean()
    rs = ma_up / ma_dn.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def session_vwap(df):
    day = df.index.floor("D")
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    return pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)


def enrich(df):
    o = df.copy()
    o["ema9"] = ema(o["close"], 9)
    o["ema21"] = ema(o["close"], 21)
    o["rsi7"] = rsi(o["close"], 7)
    o["atr14"] = atr(o, 14)
    o["vwap"] = session_vwap(o)
    o["vol_sma"] = o["volume"].rolling(20).mean()
    o["body_r"] = (o["close"] - o["open"]).abs() / (o["high"] - o["low"]).replace(0, np.nan)
    o["atr_pct"] = o["atr14"] / o["close"]
    o["ema_sep"] = (o["ema9"] - o["ema21"]).abs() / o["close"]
    o["bias"] = 0
    o.loc[(o["ema9"] > o["ema21"]) & (o["close"] > o["vwap"]), "bias"] = 1
    o.loc[(o["ema9"] < o["ema21"]) & (o["close"] < o["vwap"]), "bias"] = -1
    return o


def week_monday(ts):
    t = pd.Timestamp(ts).tz_convert("UTC")
    return (t - pd.Timedelta(days=int(t.weekday()))).normalize()


@dataclass
class Trade:
    symbol: str
    side: str
    score: int
    entry_time: str
    entry: float
    stop: float
    take: float
    exit_time: str
    exit: float
    reason: str
    pnl_usd: float
    pnl_r: float
    risk_usd: float
    notional: float
    week: str
    equity_after: float


def score_at(df5, i, bias_1h, bias_15):
    if bias_1h == 0 or bias_15 == 0 or bias_1h != bias_15:
        return None, 0, {}
    ts = df5.index[i]
    if not (12 <= ts.hour < 20):
        return None, 0, {}
    row, prev = df5.iloc[i], df5.iloc[i - 1]
    side = "long" if bias_1h == 1 else "short"
    f = {
        "htf": True,
        "mtf": True,
        "ltf": (row["ema9"] > row["ema21"]) if side == "long" else (row["ema9"] < row["ema21"]),
        "vwap": False,
        "vol": bool(row["vol_sma"] and row["volume"] >= 1.5 * row["vol_sma"]),
        "candle": False,
        "rsi": False,
        "regime": bool(0.0008 <= row["atr_pct"] <= 0.01 and row["ema_sep"] >= 0.00012),
    }
    touched = prev["low"] <= prev["vwap"] <= prev["high"]
    if side == "long":
        reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * 1.0008
        f["vwap"] = bool(touched and reclaim)
        f["candle"] = bool(row["close"] > row["open"] and row["body_r"] >= 0.55 and row["close"] >= prev["close"])
        f["rsi"] = bool(45 <= row["rsi7"] <= 68)
    else:
        reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * 0.9992
        f["vwap"] = bool(touched and reclaim)
        f["candle"] = bool(row["close"] < row["open"] and row["body_r"] >= 0.55 and row["close"] <= prev["close"])
        f["rsi"] = bool(32 <= row["rsi7"] <= 55)
    sc = sum(1 for v in f.values() if v)
    if not f["vwap"] or sc < MIN_SCORE:
        return None, sc, f
    return side, sc, f


def prepare(sym_5, sym_15, sym_1h):
    e5, e15, e1h = enrich(sym_5), enrich(sym_15), enrich(sym_1h)
    e5["b15"] = e15["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    e5["b1h"] = e1h["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    return e5.dropna()


def run_portfolio(frames: dict, risk_pct: float, weekly_lock: float, daily_halt_r: float, weekly_halt: float):
    # Build global event candidates
    events = []
    for sym, df in frames.items():
        for i in range(50, len(df) - 1):
            side, sc, _ = score_at(df, i, int(df.iloc[i]["b1h"]), int(df.iloc[i]["b15"]))
            if side:
                events.append((df.index[i], sym, side, sc, i))
    events.sort(key=lambda x: x[0])

    equity = START
    peak = START
    trades: list[Trade] = []
    busy_until: dict[str, pd.Timestamp] = {}
    # track open count approx via busy
    week_start_eq: dict = {}
    week_locked: set = set()
    week_halted: set = set()
    day_pnl_r: dict = {}

    for ts, sym, side, sc, i in events:
        wk = week_monday(ts)
        day = ts.normalize()
        if wk not in week_start_eq:
            week_start_eq[wk] = equity
        if wk in week_locked or wk in week_halted:
            continue
        week_ret = (equity - week_start_eq[wk]) / week_start_eq[wk]
        if week_ret >= weekly_lock:
            week_locked.add(wk)
            continue
        if week_ret <= -abs(weekly_halt):
            week_halted.add(wk)
            continue
        if day_pnl_r.get(day, 0) <= -abs(daily_halt_r):
            continue
        if sym in busy_until and ts <= busy_until[sym]:
            continue
        # max 2 symbols busy
        open_n = sum(1 for s, until in busy_until.items() if ts <= until)
        if open_n >= 2:
            continue

        df = frames[sym]
        row = df.iloc[i]
        entry = float(row["close"] * (1 + SLIP / 2 if side == "long" else 1 - SLIP / 2))
        dist = float(min(0.0035, max(0.0012, 1.05 * row["atr14"] / entry)))
        if dist * RR < FEE_RT * 2.2:
            continue
        if side == "long":
            stop, take = entry * (1 - dist), entry * (1 + dist * RR)
        else:
            stop, take = entry * (1 + dist), entry * (1 - dist * RR)
        risk_usd = equity * risk_pct
        notional = risk_usd / dist
        if notional / LEVERAGE > equity * 0.9:
            notional = equity * 0.9 * LEVERAGE
            risk_usd = notional * dist

        exit_px = reason = exit_t = None
        bars = 0
        for j in range(i + 1, min(i + 37, len(df))):
            b = df.iloc[j]
            bars = j - i
            if side == "long":
                if b["low"] <= stop:
                    exit_px, reason, exit_t = stop * (1 - SLIP / 2), "sl", df.index[j]
                    break
                if b["high"] >= take:
                    exit_px, reason, exit_t = take * (1 - SLIP / 2), "tp", df.index[j]
                    break
            else:
                if b["high"] >= stop:
                    exit_px, reason, exit_t = stop * (1 + SLIP / 2), "sl", df.index[j]
                    break
                if b["low"] <= take:
                    exit_px, reason, exit_t = take * (1 + SLIP / 2), "tp", df.index[j]
                    break
        else:
            last_i = min(i + 36, len(df) - 1)
            exit_px, reason, exit_t = float(df.iloc[last_i]["close"]), "time", df.index[last_i]
            bars = last_i - i

        pnl_pct = ((exit_px - entry) / entry if side == "long" else (entry - exit_px) / entry) - FEE_RT
        pnl_usd = notional * pnl_pct
        pnl_r = pnl_pct / dist
        equity += pnl_usd
        peak = max(peak, equity)
        day_pnl_r[day] = day_pnl_r.get(day, 0) + pnl_r
        trades.append(
            Trade(
                symbol=sym,
                side=side,
                score=sc,
                entry_time=str(ts),
                entry=round(entry, 8),
                stop=round(stop, 8),
                take=round(take, 8),
                exit_time=str(exit_t),
                exit=round(exit_px, 8),
                reason=reason,
                pnl_usd=round(pnl_usd, 2),
                pnl_r=round(pnl_r, 3),
                risk_usd=round(risk_usd, 2),
                notional=round(notional, 2),
                week=str(wk.date()),
                equity_after=round(equity, 2),
            )
        )
        busy_until[sym] = exit_t
        # re-check weekly lock after trade
        week_ret = (equity - week_start_eq[wk]) / week_start_eq[wk]
        if week_ret >= weekly_lock:
            week_locked.add(wk)
        if week_ret <= -abs(weekly_halt):
            week_halted.add(wk)

    return trades, equity, peak


def weekly_breakdown(trades, start_eq=START):
    if not trades:
        return []
    weeks = sorted({t.week for t in trades})
    # also include empty weeks in range
    first = pd.Timestamp(min(weeks), tz="UTC")
    last = pd.Timestamp(max(weeks), tz="UTC")
    all_w = pd.date_range(first, last, freq="W-MON", tz="UTC")
    eq = start_eq
    out = []
    for w in all_w:
        key = str(w.date())
        wt = [t for t in trades if t.week == key]
        pnl = sum(t.pnl_usd for t in wt)
        ret = 100 * pnl / eq if eq else 0
        eq2 = eq + pnl
        out.append(
            dict(
                week=key,
                trades=len(wt),
                pnl=round(pnl, 2),
                ret_pct=round(ret, 2),
                hit_3=ret >= 3.0,
                equity_end=round(eq2, 2),
                tp=sum(1 for t in wt if t.reason == "tp"),
                sl=sum(1 for t in wt if t.reason == "sl"),
            )
        )
        eq = eq2
    return out


def main():
    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(days=DAYS)
    warm = start - pd.Timedelta(days=10)
    start_ms, end_ms = int(warm.timestamp() * 1000), int(end.timestamp() * 1000)
    wstart = pd.Timestamp(start).tz_convert("UTC")

    print("=" * 72)
    print("TARGET +3%/WEEK — selective multi-coin A+ portfolio")
    print(f"{start.date()} → {end.date()} | {len(UNIVERSE)} coins | score≥{MIN_SCORE}")
    print("=" * 72)

    frames = {}
    for sym in UNIVERSE:
        print(f"load {sym}", flush=True)
        try:
            d5 = fetch_klines(sym, "5m", start_ms, end_ms)
            d15 = fetch_klines(sym, "15m", start_ms, end_ms)
            d1h = fetch_klines(sym, "1h", start_ms, end_ms)
        except Exception as e:
            print("  fail", e)
            continue
        if d5.empty:
            continue
        data = prepare(d5, d15, d1h)
        data = data[data.index >= wstart]
        frames[sym] = data
        print(f"  bars={len(data)}")

    variants = [
        ("R1.0_lock3.2", 0.010, 0.032, 2.5, 0.04),
        ("R1.2_lock3.2", 0.012, 0.032, 2.5, 0.04),
        ("R1.5_lock3.5", 0.015, 0.035, 2.5, 0.05),
        ("R1.2_nolock", 0.012, 9.0, 2.5, 0.04),
        ("R0.8_lock3.0", 0.008, 0.030, 2.0, 0.035),
    ]

    report = {"window": {"start": start.isoformat(), "end": end.isoformat()}, "universe": list(frames), "variants": {}}
    best = None

    for name, risk, wlock, dhalt, whalt in variants:
        print(f"\n>>> {name}", flush=True)
        trades, eq, peak = run_portfolio(frames, risk, wlock, dhalt, whalt)
        weeks = weekly_breakdown(trades)
        # ensure 6 weeks slots from calendar
        cal = pd.date_range(week_monday(wstart), week_monday(pd.Timestamp(end).tz_convert("UTC")), freq="W-MON", tz="UTC")
        # rebuild weeks on calendar with equity compounding even if empty
        eq_c = START
        cal_weeks = []
        for w in cal[-6:]:
            key = str(w.date())
            wt = [t for t in trades if t.week == key]
            pnl = sum(t.pnl_usd for t in wt)
            ret = 100 * pnl / eq_c if eq_c else 0
            eq_c2 = eq_c + pnl
            cal_weeks.append(
                dict(
                    week=key,
                    trades=len(wt),
                    pnl=round(pnl, 2),
                    ret_pct=round(ret, 2),
                    hit_3=ret >= 3.0,
                    equity_end=round(eq_c2, 2),
                    tp=sum(1 for t in wt if t.reason == "tp"),
                    sl=sum(1 for t in wt if t.reason == "sl"),
                )
            )
            eq_c = eq_c2
        hit = sum(1 for w in cal_weeks if w["hit_3"])
        wins = sum(1 for t in trades if t.pnl_usd > 0)
        dd = 0.0
        eq_path = START
        peak_e = START
        for t in trades:
            eq_path += t.pnl_usd  # already absolute; use equity_after
            peak_e = max(peak_e, t.equity_after)
            dd = max(dd, (peak_e - t.equity_after) / peak_e)
        stats = dict(
            name=name,
            risk=risk,
            trades=len(trades),
            wr=round(100 * wins / len(trades), 1) if trades else 0,
            end_equity=round(eq, 2),
            total_ret=round(100 * (eq / START - 1), 2),
            max_dd=round(dd * 100, 2),
            weeks=cal_weeks,
            hit=hit,
            all_hit=hit == 6,
        )
        report["variants"][name] = {**stats, "sample_trades": [asdict(t) for t in trades[:8] + trades[-4:]]}
        print(
            f"  ret={stats['total_ret']}% hit={hit}/6 DD={stats['max_dd']}% trades={stats['trades']} WR={stats['wr']}%"
        )
        for w in cal_weeks:
            print(f"    {'✓' if w['hit_3'] else '✗'} {w['week']} {w['ret_pct']:+.2f}% n={w['trades']}")
        score = (hit, stats["total_ret"], -stats["max_dd"])
        if best is None or score > best[0]:
            best = (score, name, stats, trades)

    report["best"] = best[1]
    report["best_stats"] = best[2]
    report["best_all_trades"] = [asdict(t) for t in best[3]]
    report["verdict"] = (
        "TARGET MET: every week ≥3%"
        if best[2]["all_hit"]
        else f"TARGET NOT MET. Best variant {best[1]} hit {best[2]['hit']}/6 weeks. "
        "Forcing 3%/week every week on this 6-week sample required either unavailable edge "
        "or destructive overtrading in prior tests."
    )
    print("\n" + "=" * 72)
    print(report["verdict"])
    print("=" * 72)
    with open("target3_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Wrote target3_report.json")


if __name__ == "__main__":
    main()
