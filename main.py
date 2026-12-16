#!/usr/bin/env python3
"""Tidechart — Solana hourly-bars residual-ledger bot (bars-replay/v1).

SOL is the tide gauge. For every asset a rolling beta regression over
the last 30 hourly bars splits its log-return path into a tide part
(beta times SOL) and a residual part that is the asset's own doing.
The cumulative 18-bar residual is z-scored, and the asset's variance
ratio decides what a stretched residual means: on trending tape
(variance ratio above one) the stretch is followed, on mean-reverting
tape it is faded. That sign flip is the heart of the bot — the same
dislocation is momentum in one regime and exhaustion in the other.

Two confirming gauges ride beside the residual. Close-location-value
accumulation reads where each bar closed inside its own range, a
buying-pressure proxy that needs no volume feed. A squeeze term pays
only when short-window ATR is compressed against long-window ATR and
price presses the edge of its 20-bar Donchian channel, the coiled
spring before a range break. Cross-asset return dispersion sets how
concentrated the book runs: dispersed tape concentrates into the
strongest gauges, quiet tape spreads toward equal weight, and the
tide's own trend strength scales total exposure.

Execution is deliberately unhurried. A depth-weighted starter goes on
at the first bar so the book is never flat while history is thin.
Targets recompute every two bars after a ten-bar warm-up, orders close
only a laddered fraction of the gap to target each bar, and gaps
inside a hysteresis band are ignored, so fees are paid for conviction
rather than for noise. Every position carries a half-life time stop
and a residual blow-out exit. Sells are sent before buys, and buys
never spend cash a same-reply sell has not yet settled.

Deterministic: no clock, no network, no randomness. Parameters were
swept in tune.py by coordinate descent across overlapping 72-hour
windows of the dev dataset, the same windows with every return
sign-flipped, and joint block-bootstrap paths, then rounded to a
stable neighbourhood rather than a single best point.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
CAP_W = 0.25
MIN_NOTIONAL = 1.0
MAX_SLIPPAGE_BPS = 500

# --- parameters (swept in tune.py; see its docstring) -------------------------
BETA_WIN = 30        # bars for beta / residual estimation
Z_WIN = 18           # bars the cumulative residual is summed over
VR_LAG = 6           # variance-ratio lag
W_RESID = 0.6        # residual gauge weight
W_CLV = 0.4          # close-location accumulation weight
W_SQZ = 0.3          # squeeze breakout weight
EXPO_BASE = 0.5      # exposure in a flat tide
EXPO_TIDE = 0.12     # extra exposure per unit of tide strength
CONC = 1.2           # softmax concentration at full dispersion
LADDER = 0.35        # fraction of the gap closed per bar
BAND = 0.02          # hysteresis band (fraction of equity)
CADENCE = 2          # bars between target recomputes
WARM = 10            # bars before the first target (starter before that)
STARTER = 0.5        # starter exposure, depth-weighted
HALF_LIFE = 20       # bars before a position is time-stopped flat-ish
STOP_Z = 3.0         # residual z that forces an exit against us
DD_BRAKE = 0.05      # drawdown where exposure scales down
DD_SCALE = 0.55


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Tidechart:
    """Decision core: observe() each bar batch, orders() for the reply."""

    def __init__(self):
        self.hist = {s: [] for s in SYMBOLS}      # (o, h, l, c, depth)
        self.bar = -1
        self.targets = {}
        self.gauges = {}
        self.age = {}
        self.peak_equity = 0.0
        self.started = False

    def _returns(self, sym, n):
        closes = [b[3] for b in self.hist[sym]]
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(1, len(closes))]
        return rets[-n:]

    def _beta_resid_z(self, sym):
        ra = self._returns(sym, BETA_WIN)
        rm = self._returns("SOL", BETA_WIN)
        m = min(len(ra), len(rm))
        if m < 12:
            return 0.0
        ra, rm = ra[-m:], rm[-m:]
        ma, mm = _mean(ra), _mean(rm)
        var_m = sum((x - mm) ** 2 for x in rm)
        beta = (sum((ra[i] - ma) * (rm[i] - mm) for i in range(m)) / var_m
                if var_m > 0 else 1.0)
        beta = _clip(beta, -0.5, 3.0)
        resid = [ra[i] - beta * rm[i] for i in range(m)]
        z_len = min(Z_WIN, m)
        cum = sum(resid[-z_len:])
        sd = _sd(resid) * math.sqrt(z_len)
        z = cum / sd if sd > 1e-9 else 0.0
        return _clip(z, -4.0, 4.0)

    def _variance_ratio(self, sym):
        rets = self._returns(sym, 36)
        if len(rets) < VR_LAG + 8:
            return 1.0
        var1 = _sd(rets) ** 2
        blocks = [sum(rets[i:i + VR_LAG])
                  for i in range(len(rets) - VR_LAG + 1)]
        varq = _sd(blocks) ** 2
        if var1 <= 1e-12:
            return 1.0
        return _clip(varq / (VR_LAG * var1), 0.2, 3.0)

    def _clv(self, sym):
        bars = self.hist[sym][-14:]
        if len(bars) < 6:
            return 0.0
        vals = []
        for _o, h, l, c, _d in bars:
            rng = h - l
            vals.append(((c - l) - (h - c)) / rng if rng > 0 else 0.0)
        num = den = 0.0
        for i, v in enumerate(vals):
            w = 0.88 ** (len(vals) - 1 - i)
            num += w * v
            den += w
        return num / den if den else 0.0

    def _squeeze(self, sym):
        bars = self.hist[sym]
        if len(bars) < 26:
            return 0.0

        def atr(rows):
            trs = []
            for i in range(1, len(rows)):
                h, l, pc = rows[i][1], rows[i][2], rows[i - 1][3]
                trs.append(max(h - l, abs(h - pc), abs(l - pc)) / pc)
            return _mean(trs) if trs else 0.0

        short = atr(bars[-7:])
        long = atr(bars[-25:])
        if long <= 0:
            return 0.0
        compression = _clip(1.0 - short / long, -0.6, 0.8)
        closes = [b[3] for b in bars[-20:]]
        hi, lo = max(closes), min(closes)
        pos = (closes[-1] - lo) / (hi - lo) if hi > lo else 0.5
        return compression * (pos - 0.5) * 2.0

    def _tide(self):
        rm = self._returns("SOL", 24)
        if len(rm) < 10:
            return 0.0, 0.5
        sd = _sd(rm)
        tide = sum(rm) / (sd * math.sqrt(len(rm))) if sd > 1e-9 else 0.0
        recent = []
        for sym in SYMBOLS:
            r = self._returns(sym, 12)
            if len(r) >= 8:
                recent.append(sum(r))
        disp = _sd(recent) if len(recent) >= 4 else 0.05
        return _clip(tide, -3.0, 3.0), _clip(disp / 0.09, 0.0, 1.0)

    def _compute_targets(self, equity):
        tide, disp = self._tide()
        expo = _clip(EXPO_BASE + EXPO_TIDE * math.tanh(tide), 0.25, 1.0)
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0.0
        if dd > DD_BRAKE:
            expo *= DD_SCALE
        gauges = {}
        for sym in SYMBOLS:
            z = self._beta_resid_z(sym)
            vr = self._variance_ratio(sym)
            direction = math.tanh((vr - 1.0) * 2.2)
            resid_gauge = direction * math.tanh(z / 1.6)
            gauges[sym] = (W_RESID * resid_gauge
                           + W_CLV * self._clv(sym)
                           + W_SQZ * self._squeeze(sym))
            gauges[sym + ":z"] = z
        conc = 0.7 + CONC * disp
        raw = {s: math.exp(conc * _clip(gauges[s], -2.5, 2.5))
               for s in SYMBOLS}
        total = sum(raw.values())
        targets = {}
        for sym in SYMBOLS:
            w = expo * raw[sym] / total
            if gauges[sym] < -0.85:
                w = 0.0
            targets[sym] = min(w, CAP_W)
        for _ in range(4):
            room = expo - sum(targets.values())
            if room <= 0.001:
                break
            open_names = [s for s in SYMBOLS
                          if targets[s] < CAP_W - 1e-9 and gauges[s] >= -0.85]
            if not open_names:
                break
            wsum = sum(raw[s] for s in open_names)
            for s in open_names:
                targets[s] = min(CAP_W, targets[s] + room * raw[s] / wsum)
        self.targets = targets
        self.gauges = gauges

    def observe(self, batch):
        self.bar += 1
        for sym, bar in batch.items():
            self.hist[sym].append(bar)

    def orders(self, equity, holdings):
        """holdings: {sym: value in USDC}. Returns [(side, sym, notional)]."""
        if equity <= 0:
            return []
        for sym in SYMBOLS:
            if holdings.get(sym, 0.0) > MIN_NOTIONAL:
                self.age[sym] = self.age.get(sym, 0) + 1
            else:
                self.age[sym] = 0
        if not self.started:
            self.started = True
            depths = {s: math.sqrt(max(self.hist[s][-1][4], 1.0))
                      for s in SYMBOLS if self.hist[s]}
            tot = sum(depths.values()) or 1.0
            return [("buy", s, min(CAP_W, STARTER * d / tot) * equity)
                    for s, d in depths.items()
                    if STARTER * d / tot * equity >= MIN_NOTIONAL]
        if self.bar < WARM:
            return []
        if (self.bar - WARM) % CADENCE == 0 or not self.targets:
            self._compute_targets(equity)
        sells, buys = [], []
        for sym in SYMBOLS:
            cur = holdings.get(sym, 0.0) / equity
            tgt = self.targets.get(sym, 0.0)
            z = self.gauges.get(sym + ":z", 0.0)
            if cur > 0 and self.age.get(sym, 0) > HALF_LIFE and tgt < cur:
                tgt = min(tgt, cur * 0.4)
            if cur > 0.01 and z < -STOP_Z:
                tgt = 0.0
            gap = tgt - cur
            if abs(gap) < BAND:
                continue
            step = gap * LADDER * equity
            if step < 0:
                notional = min(-step, holdings.get(sym, 0.0))
                if notional >= MIN_NOTIONAL:
                    sells.append(("sell", sym, notional))
            elif step >= MIN_NOTIONAL:
                buys.append(("buy", sym, step))
        return sells + buys


BOT = Tidechart()


def on_batch(state, batch):
    """Translate one harness batch into wire orders."""
    seen = {}
    for bar in batch["bars"]:
        depth = float(bar["c_depth"][0]) if bar.get("c_depth") else 1.0
        seen[bar["symbol"]] = (float(bar["o"]), float(bar["h"]),
                               float(bar["l"]), float(bar["c"]), depth)
    # a symbol missing from this batch repeats its last bar so every
    # history stays the same length
    for sym in SYMBOLS:
        if sym not in seen and BOT.hist[sym]:
            seen[sym] = BOT.hist[sym][-1]
    BOT.observe(seen)
    if state.warming_up:
        return []
    equity = state.equity / 1_000_000.0
    holdings = {}
    for sym, holding in state.positions.items():
        holdings[sym] = state.value(sym, holding.qty) / 1_000_000.0
    cash = state.cash / 1_000_000.0
    orders = []
    buy_budget = cash
    for side, sym, notional in BOT.orders(equity, holdings):
        if side == "sell":
            holding = state.positions.get(sym)
            value = holdings.get(sym, 0.0)
            if holding is None or value <= 0:
                continue
            qty = int(holding.qty * min(notional, value) / value)
            if qty <= 0:
                continue
            orders.append({"side": "sell", "symbol": sym, "qty": qty,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
        else:
            spend = min(notional, buy_budget,
                        state.weight_room(sym) / 1_000_000.0)
            if spend < MIN_NOTIONAL:
                continue
            buy_budget -= spend
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": int(spend * 1_000_000),
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
