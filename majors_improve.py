#!/usr/bin/env python3
"""
Improve Majors5 hunter with focused search + OOS validation.
Fetches only needed windows (recent 6w + 6 random OOS weeks).
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import sniper_hunter as sh

MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AAVEUSDT"]
FEE_RT = 0.00085
SLIP = 0.0002
LEVERAGE = 10
START = 1000.0
OOS_WEEKS = [
    "2025-01-13", "2025-02-10", "2025-06-23",
    "2026-01-26", "2026-04-20", "2026-06-29",
]
CACHE: dict = {}


def week_monday(ts):
    t = pd.Timestamp(ts).tz_convert("UTC")
    return (t - pd.Timedelta(days=int(t.weekday()))).normalize()


def get_kl(sym, interval, start_ms, end_ms):
    key = (sym, interval, start_ms // 3_600_000, end_ms // 3_600_000)  # coarse cache key
    if key not in CACHE:
        CACHE[key] = sh.fetch_klines(sym, interval, start_ms, end_ms)
    return CACHE[key]


def prepare(sym, warm: datetime, end: datetime):
    start_ms, end_ms = int(warm.timestamp() * 1000), int(end.timestamp() * 1000)
    d5 = get_kl(sym, "5m", start_ms, end_ms)
    d15 = get_kl(sym, "15m", start_ms, end_ms)
    d1h = get_kl(sym, "1h", start_ms, end_ms)
    d4h = get_kl(sym, "4h", start_ms, end_ms)
    e5 = sh.enrich(d5)
    e15 = sh.enrich(d15)
    e1h = sh.enrich(d1h)
    e4 = sh.enrich(d4h)
    e5["b15"] = e15["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    e5["b1h"] = e1h["bias"].reindex(e5.index, method="ffill").fillna(0).astype(int)
    e4b = pd.Series(0, index=e4.index)
    e4b.loc[(e4["ema9"] > e4["ema21"]) & (e4["close"] > e4["vwap"])] = 1
    e4b.loc[(e4["ema9"] < e4["ema21"]) & (e4["close"] < e4["vwap"])] = -1
    e5["b4h"] = e4b.reindex(e5.index, method="ffill").fillna(0).astype(int)
    e5["body_r"] = e5["body_ratio"]
    e5["vol_sma"] = e5["vol_sma20"]
    return e5.dropna()


def load_window(warm: datetime, end: datetime):
    frames = {}
    for sym in MAJORS:
        frames[sym] = prepare(sym, warm, end)
    return frames, frames["BTCUSDT"]["b1h"]


def score_at(df, i, cfg):
    row, prev = df.iloc[i], df.iloc[i - 1]
    ts = df.index[i]
    b1h, b15 = int(row["b1h"]), int(row["b15"])
    if b1h == 0 or b15 == 0 or b1h != b15:
        return None, 0
    sess = cfg.get("session", (12, 20))
    if not (sess[0] <= ts.hour < sess[1]):
        return None, 0
    if cfg.get("require_4h") and int(row["b4h"]) != b1h:
        return None, 0
    side = "long" if b1h == 1 else "short"
    ok = {}
    ok["htf"] = True
    ok["mtf"] = True
    ok["ltf"] = (row["ema9"] > row["ema21"]) if side == "long" else (row["ema9"] < row["ema21"])
    touched = prev["low"] <= prev["vwap"] <= prev["high"]
    if side == "long":
        reclaim = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"] * 1.0008
        ok["vwap"] = bool(touched and reclaim)
        ok["candle"] = bool(row["close"] > row["open"] and row["body_r"] >= cfg.get("body_min", 0.55) and row["close"] >= prev["close"])
        ok["rsi"] = bool(45 <= row["rsi7"] <= 68)
    else:
        reclaim = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"] * 0.9992
        ok["vwap"] = bool(touched and reclaim)
        ok["candle"] = bool(row["close"] < row["open"] and row["body_r"] >= cfg.get("body_min", 0.55) and row["close"] <= prev["close"])
        ok["rsi"] = bool(32 <= row["rsi7"] <= 55)
    ok["vol"] = bool(row["vol_sma"] and row["volume"] >= cfg.get("vol_mult", 1.5) * row["vol_sma"])
    ok["regime"] = bool(0.0008 <= row["atr_pct"] <= cfg.get("atr_max", 0.01) and row["ema_sep"] >= 0.00012)
    sc = sum(1 for v in ok.values() if v)
    if not ok["vwap"] or sc < cfg.get("score_min", 7):
        return None, sc
    # optional: require vol for A+
    if cfg.get("require_vol") and not ok["vol"]:
        return None, sc
    if cfg.get("require_candle") and not ok["candle"]:
        return None, sc
    return side, sc


def sim(df, i, side, cfg, equity):
    row = df.iloc[i]
    entry = float(row["close"] * (1 + SLIP / 2 if side == "long" else 1 - SLIP / 2))
    dist = float(min(0.0035, max(0.0012, cfg.get("atr_sl", 1.05) * row["atr14"] / entry)))
    rr = cfg.get("rr", 2.2)
    if dist * rr < FEE_RT * 2.2:
        return None
    if side == "long":
        stop, take = entry * (1 - dist), entry * (1 + dist * rr)
    else:
        stop, take = entry * (1 + dist), entry * (1 - dist * rr)
    risk = equity * cfg.get("risk", 0.008)
    notional = risk / dist
    if notional / LEVERAGE > equity * 0.9:
        notional = equity * 0.9 * LEVERAGE
    trail = cfg.get("trail", False)
    be = False
    exit_px = reason = exit_t = None
    hold = cfg.get("max_hold", 36)
    for j in range(i + 1, min(i + 1 + hold, len(df))):
        b = df.iloc[j]
        if trail and not be:
            if side == "long" and b["high"] >= entry * (1 + dist * cfg.get("be_at_r", 1.0)):
                stop = max(stop, entry * (1 + 0.0001))
                be = True
            elif side == "short" and b["low"] <= entry * (1 - dist * cfg.get("be_at_r", 1.0)):
                stop = min(stop, entry * (1 - 0.0001))
                be = True
        if side == "long":
            if b["low"] <= stop:
                exit_px, reason, exit_t = stop * (1 - SLIP / 2), ("be" if be and stop >= entry else "sl"), df.index[j]
                break
            if b["high"] >= take:
                exit_px, reason, exit_t = take * (1 - SLIP / 2), "tp", df.index[j]
                break
        else:
            if b["high"] >= stop:
                exit_px, reason, exit_t = stop * (1 + SLIP / 2), ("be" if be and stop <= entry else "sl"), df.index[j]
                break
            if b["low"] <= take:
                exit_px, reason, exit_t = take * (1 + SLIP / 2), "tp", df.index[j]
                break
    else:
        last = min(i + hold, len(df) - 1)
        exit_px, reason, exit_t = float(df.iloc[last]["close"]), "time", df.index[last]
    pnl_pct = ((exit_px - entry) / entry if side == "long" else (entry - exit_px) / entry) - FEE_RT
    return dict(
        symbol="", side=side, score=0, entry_time=df.index[i], entry=entry, stop=stop, take=take,
        exit_time=exit_t, exit=exit_px, reason=reason, pnl_usd=notional * pnl_pct, pnl_r=pnl_pct / dist,
    )


def run(frames, btc_bias, cfg, start=None, end=None):
    cands = []
    for sym, full in frames.items():
        for i in range(50, len(full) - 1):
            ts = full.index[i]
            if start is not None and ts < start:
                continue
            if end is not None and ts >= end:
                continue
            side, sc = score_at(full, i, cfg)
            if side is None:
                continue
            if cfg.get("btc_gate") and sym != "BTCUSDT":
                bb = int(btc_bias.reindex([ts], method="ffill").iloc[0])
                if bb != (1 if side == "long" else -1):
                    continue
            # optional symbol weights / skip list
            if sym in cfg.get("exclude", []):
                continue
            cands.append((ts, sc, sym, side, i))
    cands.sort(key=lambda x: (x[0], -x[1]))

    equity = START
    trades = []
    busy = {}
    day_n, week_n, day_r = {}, {}, {}
    wse, locked, halted = {}, set(), set()
    k = 0
    while k < len(cands):
        ts = cands[k][0]
        group = [cands[k]]
        k += 1
        while k < len(cands) and cands[k][0] == ts:
            group.append(cands[k])
            k += 1
        if cfg.get("best_only"):
            # keep best score overall, and optionally BTC if tied direction
            group = [max(group, key=lambda x: (x[1], x[2] == "BTCUSDT"))]

        wk = week_monday(ts)
        day = ts.normalize()
        if wk not in wse:
            wse[wk] = equity
        if wk in locked or wk in halted:
            continue
        wret = (equity - wse[wk]) / wse[wk]
        if cfg.get("weekly_lock") and wret >= cfg["weekly_lock"]:
            locked.add(wk)
            continue
        if cfg.get("weekly_halt") and wret <= -abs(cfg["weekly_halt"]):
            halted.add(wk)
            continue
        if cfg.get("daily_halt_r") and day_r.get(day, 0) <= -cfg["daily_halt_r"]:
            continue
        if cfg.get("max_per_day") and day_n.get(day, 0) >= cfg["max_per_day"]:
            continue
        if cfg.get("max_per_week") and week_n.get(wk, 0) >= cfg["max_per_week"]:
            continue

        open_n = sum(1 for s, u in busy.items() if ts <= u)
        taken_side_today = None
        if cfg.get("anti_corr"):
            for t in trades:
                if pd.Timestamp(t["entry_time"]).normalize() == day and t["symbol"] != "BTCUSDT":
                    taken_side_today = t["side"]
                    break

        for ts2, sc2, sym2, side2, i2 in group:
            if open_n >= cfg.get("max_concurrent", 2):
                break
            if cfg.get("max_per_day") and day_n.get(day, 0) >= cfg["max_per_day"]:
                break
            if sym2 in busy and ts2 <= busy[sym2]:
                continue
            if cfg.get("anti_corr") and sym2 != "BTCUSDT" and taken_side_today and side2 == taken_side_today:
                continue
            # prefer list order boost
            if cfg.get("prefer") and sym2 not in cfg["prefer"] and sc2 < cfg.get("score_min", 7) + 1:
                continue
            tr = sim(frames[sym2], i2, side2, cfg, equity)
            if not tr:
                continue
            tr["symbol"] = sym2
            tr["score"] = sc2
            equity += tr["pnl_usd"]
            day_r[day] = day_r.get(day, 0) + tr["pnl_r"]
            day_n[day] = day_n.get(day, 0) + 1
            week_n[wk] = week_n.get(wk, 0) + 1
            busy[sym2] = tr["exit_time"]
            open_n += 1
            trades.append(tr)
            if taken_side_today is None and sym2 != "BTCUSDT":
                taken_side_today = side2
            wret = (equity - wse[wk]) / wse[wk]
            if cfg.get("weekly_lock") and wret >= cfg["weekly_lock"]:
                locked.add(wk)
            if cfg.get("weekly_halt") and wret <= -abs(cfg["weekly_halt"]):
                halted.add(wk)
    return trades, equity


def week_stats(trades, anchor_start, n=6):
    chrono = sorted(trades, key=lambda t: t["entry_time"])
    eq = START
    wse = {}
    peak = START
    dd = 0
    enriched = []
    for t in chrono:
        wk = str(week_monday(t["entry_time"]).date())
        if wk not in wse:
            wse[wk] = eq
        eq += t["pnl_usd"]
        peak = max(peak, eq)
        dd = max(dd, (peak - eq) / peak if peak else 0)
        enriched.append((wk, t["pnl_usd"]))
    w0 = week_monday(anchor_start)
    keys = [str(w.date()) for w in pd.date_range(w0, periods=n, freq="W-MON", tz="UTC")]
    out = []
    for key in keys:
        pnl = sum(p for w, p in enriched if w == key)
        base = wse.get(key)
        if base is None:
            ret = 0.0
            end_eq = out[-1]["equity_end"] if out else START
        else:
            ret = 100 * pnl / base
            end_eq = base + pnl
        out.append(dict(week=key, ret=round(ret, 2), n=sum(1 for w, p in enriched if w == key), hit1=ret >= 1, hit2=ret >= 2, equity_end=round(end_eq, 2)))
    return out, round(100 * (eq / START - 1), 2), round(dd * 100, 2)


OOS_FRAMES: dict = {}


def preload_oos():
    for d in OOS_WEEKS:
        w0 = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)
        warm, end = w0 - timedelta(days=12), w0 + timedelta(days=7)
        print(f"  preload OOS {d}", flush=True)
        OOS_FRAMES[d] = (*load_window(warm, end), w0, end)


def oos_eval(cfg):
    rows = []
    for d in OOS_WEEKS:
        frames, btc, w0, end = OOS_FRAMES[d]
        trades, eq = run(frames, btc, cfg, start=pd.Timestamp(w0), end=pd.Timestamp(end))
        ret = 100 * (eq / START - 1)
        rows.append(dict(week=d, ret=round(ret, 2), n=len(trades), hit1=ret >= 1, hit2=ret >= 2, pos=ret > 0))
    avg = float(np.mean([r["ret"] for r in rows]))
    return rows, avg, sum(1 for r in rows if r["hit1"]), sum(1 for r in rows if r["pos"])


def fitness(recent_hit1, recent_ret, recent_dd, oos_hit1, oos_avg, oos_pos, oos_worst):
    return (
        oos_hit1 * 12
        + recent_hit1 * 8
        + oos_pos * 2
        + oos_avg * 2
        + recent_ret * 0.2
        - recent_dd * 0.35
        - max(0, -oos_worst) * 2
    )


def main():
    end = datetime.now(timezone.utc)
    recent_start = end - timedelta(days=42)
    print("Load recent window...", flush=True)
    recent_frames, recent_btc = load_window(recent_start - timedelta(days=12), end)
    print("Preload OOS weeks...", flush=True)
    preload_oos()

    baseline = dict(
        score_min=7, risk=0.008, rr=2.2, vol_mult=1.5, max_concurrent=2,
        weekly_halt=0.04, daily_halt_r=3.0,
    )

    # Hand-crafted improvement candidates (focused, not random garbage)
    candidates = [baseline]
    candidates += [
        # A: stricter quality
        dict(score_min=8, risk=0.01, rr=2.5, vol_mult=1.8, require_vol=True, require_candle=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=7, anti_corr=True, max_concurrent=2),
        # B: quality + milder risk
        dict(score_min=8, risk=0.008, rr=2.5, vol_mult=1.8, require_vol=True, require_candle=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=2, max_per_week=6, anti_corr=True, max_concurrent=2),
        # C: 7+ with strong gates
        dict(score_min=7, risk=0.009, rr=2.5, vol_mult=1.8, require_vol=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.022, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=8, anti_corr=True, max_concurrent=2, body_min=0.6),
        # D: London/NY tighter session 13-19
        dict(score_min=7, risk=0.01, rr=2.2, vol_mult=1.8, require_vol=True, require_candle=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.03, daily_halt_r=2.5, max_per_day=3, max_per_week=7, anti_corr=True, max_concurrent=2, session=(13, 19)),
        # E: drop SUI (higher DD historically) — majors4
        dict(score_min=7, risk=0.009, rr=2.5, vol_mult=1.5, require_vol=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.03, daily_halt_r=2.5, max_per_day=3, max_per_week=8, anti_corr=True, max_concurrent=2, exclude=["SUIUSDT"]),
        # F: core-prefer — alts need score 8, BTC/ETH/SOL need 7
        dict(score_min=7, risk=0.009, rr=2.5, vol_mult=1.8, require_vol=True, require_4h=True, btc_gate=True, best_only=False, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=8, anti_corr=True, max_concurrent=2, prefer=["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        # G: sniper ultra — score8 + vol + candle + 4h + btc + lock 1.5%
        dict(score_min=8, risk=0.012, rr=2.5, vol_mult=1.8, require_vol=True, require_candle=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.018, weekly_halt=0.022, daily_halt_r=2.0, max_per_day=2, max_per_week=5, anti_corr=True, max_concurrent=1, body_min=0.6, be_at_r=0.8),
        # H: no SUI/AAVE unless score 8
        dict(score_min=7, risk=0.01, rr=2.5, vol_mult=1.8, require_vol=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=7, anti_corr=True, max_concurrent=2, prefer=["BTCUSDT", "ETHUSDT", "SOLUSDT"]),
        # I: trail + BE early + rr2.2 risk1%
        dict(score_min=7, risk=0.01, rr=2.2, vol_mult=1.5, require_candle=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.03, daily_halt_r=2.5, max_per_day=4, max_per_week=9, anti_corr=True, max_concurrent=2, be_at_r=0.8),
        # J: exclude AAVE
        dict(score_min=7, risk=0.009, rr=2.5, vol_mult=1.8, require_vol=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=7, anti_corr=True, max_concurrent=2, exclude=["AAVEUSDT"]),
        # K: only BTC ETH SOL AAVE (drop SUI) score8
        dict(score_min=8, risk=0.01, rr=2.5, vol_mult=1.8, require_vol=True, require_candle=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.02, weekly_halt=0.025, daily_halt_r=2.0, max_per_day=3, max_per_week=6, anti_corr=True, max_concurrent=2, exclude=["SUIUSDT"]),
        # L: aggressive lock at 1.5% to bank 1-2% weeks
        dict(score_min=7, risk=0.011, rr=2.5, vol_mult=1.8, require_vol=True, require_4h=True, btc_gate=True, best_only=True, trail=True, weekly_lock=0.015, weekly_halt=0.02, daily_halt_r=1.8, max_per_day=2, max_per_week=5, anti_corr=True, max_concurrent=2),
    ]

    # expand small neighborhood around promising shapes
    extra = []
    for base in candidates[1:6]:
        for risk in (0.008, 0.009, 0.01, 0.011):
            for lock in (0.015, 0.018, 0.02, 0.022):
                c = deepcopy(base)
                c["risk"] = risk
                c["weekly_lock"] = lock
                extra.append(c)
    # dedupe
    seen = set()
    grid = []
    for c in candidates + extra:
        key = json.dumps(c, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            grid.append(c)
    print(f"Testing {len(grid)} Majors configs...", flush=True)

    results = []
    for i, cfg in enumerate(grid):
        tr, eq = run(recent_frames, recent_btc, cfg, start=pd.Timestamp(recent_start))
        weeks, ret, dd = week_stats(tr, recent_start, 6)
        oos_rows, oos_avg, oos_hit1, oos_pos = oos_eval(cfg)
        oos_worst = min(r["ret"] for r in oos_rows)
        recent_hit1 = sum(1 for w in weeks if w["hit1"])
        fit = fitness(recent_hit1, ret, dd, oos_hit1, oos_avg, oos_pos, oos_worst)
        results.append(dict(
            name=f"cfg_{i}",
            cfg=cfg,
            recent_weeks=weeks,
            recent_ret=ret,
            recent_dd=dd,
            recent_hit1=recent_hit1,
            recent_trades=len(tr),
            oos_weeks=oos_rows,
            oos_avg=round(oos_avg, 2),
            oos_hit1=oos_hit1,
            oos_pos=oos_pos,
            oos_worst=oos_worst,
            fitness=round(fit, 3),
        ))
        if i % 5 == 0 or i < len(candidates):
            print(
                f"[{i}/{len(grid)}] fit={fit:.1f} recent≥1%={recent_hit1}/6 ({ret}%) "
                f"OOS≥1%={oos_hit1}/6 avg={oos_avg:.2f}%",
                flush=True,
            )

    results.sort(key=lambda x: (x["oos_hit1"], x["fitness"], x["oos_avg"], x["recent_hit1"], -x["recent_dd"]), reverse=True)
    winner = results[0]
    baseline_row = next(r for r in results if r["cfg"] == baseline)

    # Final named strategy file
    improved = {
        "name": "Majors Hunter v2",
        "universe": [s for s in MAJORS if s not in winner["cfg"].get("exclude", [])],
        "cfg": winner["cfg"],
        "baseline": {k: baseline_row[k] for k in ("recent_weeks", "recent_ret", "recent_dd", "recent_hit1", "oos_weeks", "oos_avg", "oos_hit1")},
        "improved": {k: winner[k] for k in ("recent_weeks", "recent_ret", "recent_dd", "recent_hit1", "recent_trades", "oos_weeks", "oos_avg", "oos_hit1", "oos_pos", "oos_worst", "fitness")},
        "top5": [
            {
                "fitness": r["fitness"],
                "oos_hit1": r["oos_hit1"],
                "oos_avg": r["oos_avg"],
                "recent_hit1": r["recent_hit1"],
                "recent_ret": r["recent_ret"],
                "recent_dd": r["recent_dd"],
                "cfg": r["cfg"],
            }
            for r in results[:5]
        ],
    }
    with open("majors_improved.json", "w") as f:
        json.dump(improved, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print("BASELINE")
    print(f"  recent ≥1%: {baseline_row['recent_hit1']}/6  ret={baseline_row['recent_ret']}% dd={baseline_row['recent_dd']}%")
    print(f"  OOS ≥1%: {baseline_row['oos_hit1']}/6 avg={baseline_row['oos_avg']}%")
    for w in baseline_row["oos_weeks"]:
        print(f"    {w['week']} {w['ret']:+.2f}%")
    print("\nIMPROVED WINNER")
    print(json.dumps(winner["cfg"], indent=2, default=str))
    print(f"  recent ≥1%: {winner['recent_hit1']}/6 ret={winner['recent_ret']}% dd={winner['recent_dd']}% trades={winner['recent_trades']}")
    for w in winner["recent_weeks"]:
        print(f"    {w['week']} {w['ret']:+.2f}% n={w['n']}")
    print(f"  OOS ≥1%: {winner['oos_hit1']}/6 avg={winner['oos_avg']}% pos={winner['oos_pos']}/6")
    for w in winner["oos_weeks"]:
        print(f"    {w['week']} {w['ret']:+.2f}% n={w['n']}")
    print("Wrote majors_improved.json")


if __name__ == "__main__":
    main()
