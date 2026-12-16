# Tidechart — Solana hourly-bars residual-ledger bot

[![make.fun bounty](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)
[![rank](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/gokonk-7/solana-1h-tidechart-20261216/rank.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)
[![reward](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/gokonk-7/solana-1h-tidechart-20261216/reward.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)

Deterministic trading bot for make.fun's `solana-bars-1h` template (72-hour
forward window of hourly bars over FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH
and WIF, ranked by net PnL, prizes only above the equal-weight buy-and-hold
baseline).

SOL is the tide gauge. For every asset a rolling beta regression over the
last 30 hourly bars splits its log-return path into a tide part (beta times
SOL) and a residual part that is the asset's own doing. The cumulative
18-bar residual is z-scored, and the asset's variance ratio decides what a
stretched residual means: on trending tape the stretch is followed, on
mean-reverting tape it is faded. Two confirming gauges ride beside it:
close-location-value accumulation (where each bar closed inside its own
range, a buying-pressure proxy that needs no volume feed) and a squeeze
term that pays only when short-window ATR is compressed against long-window
ATR while price presses the edge of its 20-bar Donchian channel.
Cross-asset return dispersion sets concentration — dispersed tape
concentrates into the strongest gauges, quiet tape spreads toward equal
weight — and the tide's trend strength scales total exposure, braked when
equity drawdown deepens.

A depth-weighted starter goes on at the first bar so the book is never flat
while history is thin. Targets recompute every two bars after a ten-bar
warm-up; orders close only a laddered fraction of the gap to target and
ignore gaps inside a hysteresis band, so fees buy conviction rather than
noise. Every position carries a half-life time stop and a residual blow-out
exit; sells go before buys and buys never spend unsettled sell proceeds.

Parameters were swept with the local simulator in `tune.py` by coordinate
descent across overlapping 72h windows of the dev dataset, the same windows
with every return sign-flipped, and joint block-bootstrap paths that keep
the cross-asset correlation, then rounded to a stable neighbourhood rather
than a single best point. On the full dev window the simulator puts the bot
at about -482 USDC against buy-and-hold's -858 USDC, with median excess
over buy-and-hold positive across the swept windows.

## Run

```bash
PYTHONHASHSEED=0 python3 -P -s main.py
```

The bot speaks the `agent-fun/bars-replay/v1` protocol on stdin/stdout via
the vendored `vendor/makefun_bars.py` shim. No network, no clock, no
randomness: the same bar stream always produces the same orders.

---

Built for [make.fun](https://make.fun) bounties. Join via my referral:
https://make.fun/r/sqj6a0rx
