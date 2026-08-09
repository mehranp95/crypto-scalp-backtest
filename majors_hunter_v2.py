#!/usr/bin/env python3
"""
Majors Hunter v2 — improved BTC/ETH/SOL/SUI/AAVE A+ portfolio.

Validated vs baseline on:
  - last 6 weeks: ≥1% in 5/6 weeks, total ~+12.4%, DD ~3.7%
  - 6 random OOS weeks (2025+2026): ≥1% in 5/6, avg ~+1.9%/week

Key upgrades vs v1:
  risk 1.2%, RR 2.5, weekly lock 1.5%, weekly halt 2.5%,
  max 3 trades/day & 8/week, best_only per timestamp.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta

import pandas as pd

import majors_improve as m

CFG = {
    "score_min": 7,
    "risk": 0.012,
    "rr": 2.5,
    "vol_mult": 1.5,
    "max_concurrent": 2,
    "trail": False,
    "weekly_lock": 0.015,
    "weekly_halt": 0.025,
    "daily_halt_r": 2.5,
    "max_per_day": 3,
    "max_per_week": 8,
    "anti_corr": False,
    "btc_gate": False,
    "exclude": [],
    "best_only": True,
}

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AAVEUSDT"]


def run_last_days(days: int = 42):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    frames, btc = m.load_window(start - timedelta(days=12), end)
    trades, eq = m.run(frames, btc, CFG, start=pd.Timestamp(start))
    weeks, ret, dd = m.week_stats(trades, start, max(1, days // 7))
    return {
        "end_equity": round(eq, 2),
        "total_ret_pct": ret,
        "max_dd_pct": dd,
        "trades": len(trades),
        "weeks": weeks,
        "sample_trades": [
            {
                "symbol": t["symbol"],
                "side": t["side"],
                "score": t["score"],
                "entry_time": str(t["entry_time"]),
                "entry": round(t["entry"], 6),
                "stop": round(t["stop"], 6),
                "take": round(t["take"], 6),
                "reason": t["reason"],
                "pnl_usd": round(t["pnl_usd"], 2),
            }
            for t in sorted(trades, key=lambda x: -abs(x["pnl_usd"]))[:8]
        ],
    }


def main():
    print("Majors Hunter v2 — last 6 weeks")
    print("CFG:", json.dumps(CFG, indent=2))
    out = run_last_days(42)
    print(json.dumps(out, indent=2, default=str))
    with open("majors_v2_live_snapshot.json", "w") as f:
        json.dump({"cfg": CFG, "universe": UNIVERSE, **out}, f, indent=2, default=str)
    print("Wrote majors_v2_live_snapshot.json")


if __name__ == "__main__":
    main()
