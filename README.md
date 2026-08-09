# Crypto Scalp Backtest — VWAP Pullback

Trend-filtered VWAP pullback scalping for crypto perpetuals (leverage ≤10x).

## Strategy rules

| Piece | Rule |
|--------|------|
| Bias TF | 15m |
| Entry TF | 5m |
| Long bias | EMA9 > EMA21 **and** close > VWAP |
| Short bias | EMA9 < EMA21 **and** close < VWAP |
| Session | **Only 12:00–20:00 UTC** (London + NY) |
| Long entry | Prior bar touches VWAP → current closes back above; EMA9>EMA21; RSI(7) ∈ [40,68] |
| Short entry | Prior bar touches VWAP → current closes back below; EMA9<EMA21; RSI(7) ∈ [32,60] |
| Stop | Clamp(`1×ATR14/price`, 0.12% … 0.35%) |
| Take profit | **1.8R** |
| Time stop | 24 × 5m bars (2h) |
| Risk | 1% equity / trade; notional = risk / stop%; margin = notional / 10 |

## Modes

| Mode | Script | Report |
|------|--------|--------|
| Session VWAP scalp | `scalp_backtest.py` | `report.html` |
| A+ Sniper Hunter (Core3) | `sniper_hunter.py` | `sniper_report.html` |
| 6-week ≥3%/week research | `week6_target_research.py`, `target3_*.py` | `target3_report.html` |
| **Majors Hunter v2** (preferred for 1–2%/wk) | `majors_hunter_v2.py` | `majors_v2_report.html` |

Sniper waits for ≥7/8 confluence (1H+15m+5m, VWAP reclaim, volume, candle, RSI, vol regime), risks **0.5%**/trade, targets **2.2R**.

```bash
python3 sniper_hunter.py   # last 21 days
python3 scalp_backtest.py  # last 7 days session VWAP
```

Uses Binance public klines (no API key). Costs modeled: 0.08% RT fees + 0.02% slippage.
