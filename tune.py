#!/usr/bin/env python3
"""Tidechart tuning harness: local simulator + parameter sweep.

The strategy (mirrored in main.py) reads each asset against SOL as the
tide gauge. A rolling beta regression over the last BETA_WIN bars splits
every name's log-return path into tide (beta x SOL) and residual
(idiosyncratic) parts. The cumulative residual is z-scored; whether a
stretched residual gets faded or followed depends on the asset's own
variance ratio (VR > 1 trending tape -> follow the stretch, VR < 1
mean-reverting tape -> fade it). Two confirming gauges ride along:
close-location-value accumulation (where closes sit inside their bars,
a buying-pressure proxy) and a range-squeeze breakout term (short ATR
compressed against long ATR, then price pressing the Donchian edge).
Cross-asset return dispersion sets concentration: dispersed tape
concentrates into the strongest gauges, quiet tape spreads toward
equal weight. Entries ladder in tranches across consecutive bars
instead of jumping to target in one print, and every position carries
a half-life time stop plus a residual-normalisation exit.

This file simulates the house market model approximately (orders
decided on bar k fill at bar k+1 open, 10 bps fee + 5 bps slippage,
25% per-name cap, $1 min notional) and sweeps parameters across
overlapping 72h windows of the dev dataset, the same windows with all
returns sign-flipped (mirror uptrend), and joint block-bootstrap paths
that preserve cross-asset correlation. The objective is median excess
net PnL versus equal-weight buy-and-hold, penalised for drawdown and
for windows that miss the 8-trade guardrail.
"""

import gzip
import itertools
import json
import math
import os
import random
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
CAPITAL = 10000.0
FEE = 0.0015          # 10 bps fee + 5 bps slippage, charged per side
CAP_W = 0.25
MIN_NOTIONAL = 1.0


def load_bars():
    bars = {}
    for sym in SYMBOLS:
        path = os.path.join(HERE, "kit", "dataset", "bars", sym + ".ndjson.gz")
        rows = []
        with gzip.open(path, "rt") as fh:
            for line in fh:
                rows.append(json.loads(line))
        bars[sym] = rows
    return bars


def series_from_bars(bars):
    """Return (opens, closes, highs, lows, depths) as {sym: [float]}."""
    out = {k: {} for k in ("o", "c", "h", "l", "d")}
    for sym, rows in bars.items():
        for k in ("o", "c", "h", "l"):
            out[k][sym] = [float(r[k]) for r in rows]
        out["d"][sym] = [float(r["c_depth"][0]) for r in rows]
    return out


def mirror(series):
    """Sign-flip every bar return: rebuild OHLC paths upside down."""
    out = {k: {} for k in series}
    for sym in SYMBOLS:
        o, c, h, l = (series[k][sym] for k in "ochl")
        mo, mc, mh, ml = [o[0]], [], [], []
        price = o[0]
        for i in range(len(o)):
            ro = math.log(o[i] / (c[i - 1] if i else o[0]))
            rc = math.log(c[i] / o[i])
            rh = math.log(h[i] / o[i])
            rl = math.log(l[i] / o[i])
            open_i = price * math.exp(-ro)
            close_i = open_i * math.exp(-rc)
            mo.append(open_i) if i else None
            mc.append(close_i)
            mh.append(open_i * math.exp(-rl))
            ml.append(open_i * math.exp(-rh))
            price = close_i
        out["o"][sym] = mo[: len(o)]
        out["c"][sym] = mc
        out["h"][sym] = mh
        out["l"][sym] = ml
        out["d"][sym] = list(series["d"][sym])
    return out


def bootstrap(series, rng, length=72, block=6):
    """Joint block bootstrap of bar returns across all symbols."""
    n = len(series["c"]["SOL"])
    idx = []
    while len(idx) < length:
        start = rng.randrange(1, n - block)
        idx.extend(range(start, start + block))
    idx = idx[:length]
    out = {k: {} for k in series}
    for sym in SYMBOLS:
        o, c, h, l = (series[k][sym] for k in "ochl")
        price = o[0]
        bo, bc, bh, bl = [], [], [], []
        for i in idx:
            ro = math.log(o[i] / c[i - 1])
            rc = math.log(c[i] / o[i])
            rh = math.log(h[i] / o[i])
            rl = math.log(l[i] / o[i])
            open_i = price * math.exp(ro)
            close_i = open_i * math.exp(rc)
            bo.append(open_i)
            bc.append(close_i)
            bh.append(open_i * math.exp(rh))
            bl.append(open_i * math.exp(rl))
            price = close_i
        out["o"][sym], out["c"][sym] = bo, bc
        out["h"][sym], out["l"][sym] = bh, bl
        out["d"][sym] = [series["d"][sym][i] for i in idx]
    return out


def slice_series(series, start, length):
    return {k: {s: v[start:start + length] for s, v in d.items()}
            for k, d in series.items()}


# ---------------------------------------------------------------- strategy

DEFAULTS = dict(
    beta_win=30,        # bars for beta / residual estimation
    z_win=18,           # bars the cumulative residual is summed over
    vr_lag=6,           # variance-ratio lag
    w_resid=1.5,        # residual gauge weight
    w_clv=0.8,          # close-location accumulation weight
    w_sqz=0.9,          # squeeze breakout weight
    expo_base=0.78,     # exposure in a flat tide
    expo_tide=0.35,     # extra exposure per unit of tide strength
    conc=2.2,           # softmax concentration at full dispersion
    ladder=0.5,         # fraction of the gap closed per bar
    band=0.02,          # hysteresis band (fraction of equity)
    cadence=3,          # bars between target recomputes
    warm=10,            # bars before first target (starter before that)
    starter=0.55,       # starter exposure, depth-weighted
    half_life=30,       # bars before a position is time-stopped flat-ish
    stop_z=2.6,         # residual z that forces an exit against us
    dd_brake=0.05,      # drawdown where exposure scales down
    dd_scale=0.55,
)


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
    """Pure decision core shared by the simulator and main.py.

    Feed it one bar batch at a time via observe(); ask orders() with the
    current equity and per-symbol holding values. It returns a list of
    (side, symbol, notional) with sells first.
    """

    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.hist = {s: [] for s in SYMBOLS}      # (o,h,l,c,depth)
        self.bar = -1
        self.targets = {}
        self.age = {}                              # bars since position opened
        self.peak_equity = CAPITAL
        self.started = False

    # -- gauges ------------------------------------------------------
    def _returns(self, sym, n):
        closes = [b[3] for b in self.hist[sym]]
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(1, len(closes))]
        return rets[-n:]

    def _beta_resid_z(self, sym):
        p = self.p
        n = int(p["beta_win"])
        ra = self._returns(sym, n)
        rm = self._returns("SOL", n)
        m = min(len(ra), len(rm))
        if m < 12:
            return 0.0, 1.0
        ra, rm = ra[-m:], rm[-m:]
        ma, mm = _mean(ra), _mean(rm)
        var_m = sum((x - mm) ** 2 for x in rm)
        beta = (sum((ra[i] - ma) * (rm[i] - mm) for i in range(m)) / var_m
                if var_m > 0 else 1.0)
        beta = _clip(beta, -0.5, 3.0)
        resid = [ra[i] - beta * rm[i] for i in range(m)]
        z_len = min(int(p["z_win"]), m)
        cum = sum(resid[-z_len:])
        sd = _sd(resid) * math.sqrt(z_len)
        z = cum / sd if sd > 1e-9 else 0.0
        return _clip(z, -4.0, 4.0), beta

    def _variance_ratio(self, sym):
        lag = int(self.p["vr_lag"])
        rets = self._returns(sym, 36)
        if len(rets) < lag + 8:
            return 1.0
        var1 = _sd(rets) ** 2
        blocks = [sum(rets[i:i + lag]) for i in range(len(rets) - lag + 1)]
        varq = _sd(blocks) ** 2
        if var1 <= 1e-12:
            return 1.0
        return _clip(varq / (lag * var1), 0.2, 3.0)

    def _clv(self, sym):
        bars = self.hist[sym][-14:]
        if len(bars) < 6:
            return 0.0
        vals = []
        for o, h, l, c, _d in bars:
            rng = h - l
            vals.append(((c - l) - (h - c)) / rng if rng > 0 else 0.0)
        # exponentially weighted, recent bars count more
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
        # only pays when a compressed tape presses an edge
        return compression * (pos - 0.5) * 2.0

    def _tide(self):
        """SOL trend strength in vol units, plus cross-asset dispersion."""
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

    # -- targets -----------------------------------------------------
    def _compute_targets(self, equity):
        p = self.p
        tide, disp = self._tide()
        expo = _clip(p["expo_base"] + p["expo_tide"] * math.tanh(tide),
                     0.25, 1.0)
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0.0
        if dd > p["dd_brake"]:
            expo *= p["dd_scale"]
        gauges = {}
        for sym in SYMBOLS:
            z, _beta = self._beta_resid_z(sym)
            vr = self._variance_ratio(sym)
            # trending tape: follow the residual stretch; reverting: fade
            direction = math.tanh((vr - 1.0) * 2.2)
            resid_gauge = direction * math.tanh(z / 1.6)
            gauges[sym] = (
                p["w_resid"] * resid_gauge
                + p["w_clv"] * self._clv(sym)
                + p["w_sqz"] * self._squeeze(sym)
            )
            gauges[sym + ":z"] = z
        conc = 0.7 + p["conc"] * disp
        raw = {s: math.exp(conc * _clip(gauges[s], -2.5, 2.5)) for s in SYMBOLS}
        total = sum(raw.values())
        targets = {}
        for sym in SYMBOLS:
            w = expo * raw[sym] / total
            # a deeply negative gauge earns no seat at all
            if gauges[sym] < -0.85:
                w = 0.0
            targets[sym] = min(w, CAP_W)
        # water-fill the cap overflow back into uncapped names
        for _ in range(4):
            spent = sum(targets.values())
            room = expo - spent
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

    # -- orders ------------------------------------------------------
    def observe(self, batch):
        """batch: {sym: (o,h,l,c,depth)} for the bar just closed."""
        self.bar += 1
        for sym, bar in batch.items():
            self.hist[sym].append(bar)

    def orders(self, equity, holdings):
        """holdings: {sym: value}. Returns [(side, sym, notional)]."""
        p = self.p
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
            return [("buy", s, min(CAP_W, p["starter"] * d / tot) * equity)
                    for s, d in depths.items()
                    if p["starter"] * d / tot * equity >= MIN_NOTIONAL]
        if self.bar < int(p["warm"]):
            return []
        if (self.bar - int(p["warm"])) % int(p["cadence"]) == 0 or not self.targets:
            self._compute_targets(equity)
        sells, buys = [], []
        for sym in SYMBOLS:
            cur = holdings.get(sym, 0.0) / equity
            tgt = self.targets.get(sym, 0.0)
            z = getattr(self, "gauges", {}).get(sym + ":z", 0.0)
            # exits that ignore the ladder: aged out, or residual blew
            # through the stop against a held name
            if cur > 0 and self.age.get(sym, 0) > int(p["half_life"]) and tgt < cur:
                tgt = min(tgt, cur * 0.4)
            if cur > 0.01 and z < -p["stop_z"]:
                tgt = 0.0
            gap = tgt - cur
            if abs(gap) < p["band"]:
                continue
            step = gap * p["ladder"] * equity
            if step < 0:
                notional = min(-step, holdings.get(sym, 0.0))
                if notional >= MIN_NOTIONAL:
                    sells.append(("sell", sym, notional))
            else:
                if step >= MIN_NOTIONAL:
                    buys.append(("buy", sym, step))
        return sells + buys


# ---------------------------------------------------------------- simulator

def simulate(series, params=None):
    """Run Tidechart over one window; return (pnl, trades, max_dd)."""
    n = len(series["c"]["SOL"])
    bot = Tidechart(params)
    cash = CAPITAL
    qty = {s: 0.0 for s in SYMBOLS}
    pending = []           # orders filling at next bar open
    trades = 0
    peak = CAPITAL
    max_dd = 0.0
    for i in range(n):
        # fills at this bar's open
        for side, sym, notional in pending:
            price = series["o"][sym][i]
            if side == "buy":
                spend = min(notional, cash)
                if spend < MIN_NOTIONAL:
                    continue
                cash -= spend
                qty[sym] += spend * (1 - FEE) / price
                trades += 1
            else:
                value = qty[sym] * price
                sell_value = min(notional, value)
                if sell_value < MIN_NOTIONAL:
                    continue
                qty[sym] -= sell_value / price
                cash += sell_value * (1 - FEE)
                trades += 1
        pending = []
        batch = {s: (series["o"][s][i], series["h"][s][i], series["l"][s][i],
                     series["c"][s][i], series["d"][s][i]) for s in SYMBOLS}
        bot.observe(batch)
        holdings = {s: qty[s] * series["c"][s][i] for s in SYMBOLS}
        equity = cash + sum(holdings.values())
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        if i < n - 1:
            pending = bot.orders(equity, holdings)
    # flatten at final close
    final = cash
    for s in SYMBOLS:
        final += qty[s] * series["c"][s][-1] * (1 - FEE)
    return final - CAPITAL, trades, max_dd


def buy_and_hold(series):
    n = len(series["c"]["SOL"])
    total = 0.0
    for s in SYMBOLS:
        spend = CAPITAL / len(SYMBOLS)
        qty = spend * (1 - FEE) / series["o"][s][1]
        total += qty * series["c"][s][-1] * (1 - FEE)
    return total - CAPITAL


_BH_CACHE = {}


def evaluate(windows, params):
    excess, pnls, dds, bad = [], [], [], 0
    for w in windows:
        pnl, trades, dd = simulate(w, params)
        key = id(w)
        if key not in _BH_CACHE:
            _BH_CACHE[key] = buy_and_hold(w)
        excess.append(pnl - _BH_CACHE[key])
        pnls.append(pnl)
        dds.append(dd)
        if trades < 8 or dd > 0.25:
            bad += 1
    return dict(
        med_excess=statistics.median(excess),
        mean_excess=_mean(excess),
        med_pnl=statistics.median(pnls),
        worst_excess=min(excess),
        max_dd=max(dds),
        bad=bad,
        score=statistics.median(excess) + 0.35 * _mean(excess)
        - 400 * bad - 600 * max(0.0, max(dds) - 0.18),
    )


def build_windows(series):
    windows = []
    n = len(series["c"]["SOL"])
    for start in range(0, n - 72 + 1, 8):
        windows.append(slice_series(series, start, 72))
    mir = mirror(series)
    for start in range(0, n - 72 + 1, 8):
        windows.append(slice_series(mir, start, 72))
    rng = random.Random(20261216)
    for _ in range(24):
        windows.append(bootstrap(series, rng))
    for _ in range(12):
        windows.append(bootstrap(mir, rng))
    return windows


def main():
    bars = load_bars()
    series = series_from_bars(bars)
    print("dev bars:", len(series["c"]["SOL"]),
          "B&H full dev:", round(buy_and_hold(series), 2))
    pnl, trades, dd = simulate(series)
    print("defaults full dev: pnl", round(pnl, 2), "trades", trades,
          "max_dd", round(dd, 4))
    windows = build_windows(series)
    print("windows:", len(windows))
    base = evaluate(windows, None)
    print("defaults:", {k: round(v, 2) if isinstance(v, float) else v
                        for k, v in base.items()})

    # coordinate descent: two passes over one parameter at a time,
    # which reaches a stable neighbourhood far cheaper than a full grid
    grid = dict(
        w_resid=[0.6, 1.0, 1.5, 2.1, 2.8],
        w_clv=[0.0, 0.4, 0.8, 1.4],
        w_sqz=[0.0, 0.5, 0.9, 1.6],
        expo_base=[0.5, 0.62, 0.78, 0.92, 1.0],
        expo_tide=[0.0, 0.2, 0.35, 0.55],
        conc=[0.6, 1.2, 2.2, 3.2, 4.5],
        cadence=[2, 3, 5, 8],
        ladder=[0.25, 0.35, 0.5, 0.8, 1.0],
        starter=[0.35, 0.55, 0.75],
        warm=[6, 10, 14],
        beta_win=[20, 30, 42],
        z_win=[10, 18, 26],
        band=[0.01, 0.02, 0.04],
    )
    keys = list(grid)
    best = {k: DEFAULTS[k] for k in keys}
    best_ev = evaluate(windows, best)
    print("start score", round(best_ev["score"], 1), flush=True)
    for sweep in range(2):
        for k in keys:
            for v in grid[k]:
                if v == best[k]:
                    continue
                trial = dict(best)
                trial[k] = v
                ev = evaluate(windows, trial)
                if ev["score"] > best_ev["score"]:
                    best, best_ev = trial, ev
            print("sweep", sweep, k, "->", best[k],
                  "score", round(best_ev["score"], 1), flush=True)
    results = [(best_ev["score"], best, best_ev)]
    for score, params, ev in results[:12]:
        print(round(score, 1), params,
              "med_ex", round(ev["med_excess"], 1),
              "mean_ex", round(ev["mean_excess"], 1),
              "med_pnl", round(ev["med_pnl"], 1),
              "worst", round(ev["worst_excess"], 1),
              "dd", round(ev["max_dd"], 3), "bad", ev["bad"])
    # neighbourhood stability of the winner: one-step perturbations
    best = results[0][1]
    print("winner neighbourhood:")
    for k in keys:
        vals = grid[k]
        i = vals.index(best[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                p2 = dict(best)
                p2[k] = vals[j]
                ev = evaluate(windows, p2)
                print(" ", k, "->", vals[j], "score", round(ev["score"], 1),
                      "med_ex", round(ev["med_excess"], 1))


if __name__ == "__main__":
    main()
