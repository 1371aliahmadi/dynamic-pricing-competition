"""Simulator v3 = sim2 + opponents that REACT to our price (like KickassMoth on Oct 24).

Opponent types (one per competition):
  replay      : a recorded opponent price path (rescaled to the market), ignores us
  follower    : price_t = our price_{t-1} + offset            (offset ~ U(-1, 3))
  undercutter : price_t = max(floor, our price_{t-1} - step)  (step ~ U(0.5, 2))
  kickass     : follower (+1.7) for seasons 1-50, then from season 51 starts each season low
                and follows us with +0.2 (the regime switch seen on Oct 24)
  fixed       : constant price
Markets: like sim2, but price sensitivity b down to 0.01 (level-insensitive markets, Oct 24)
and cheaper-bonus d up to 1.2.
"""
import os, tempfile, time
import numpy as np, pandas as pd
import sim2

TYPES = ['replay', 'follower', 'undercutter', 'kickass', 'fixed']


def draw_market(rng):
    b = -np.exp(rng.uniform(np.log(0.01), np.log(0.28)))
    c = rng.uniform(0.0, 0.6) * -b
    d = rng.uniform(0.3, 1.2)
    pref = min(1.2 / -b, 90.0)
    level = rng.uniform(0.35, 1.0)
    a = np.log(level) - (b + c) * pref - 0.3 - 0.4
    return dict(a=a, b=b, c=c, d=d, mono=rng.uniform(0.3, 0.9), pref=pref)


class Opp:
    def __init__(self, kind, m, rng, raw_paths):
        self.kind, self.m, self.rng = kind, m, rng
        self.off = rng.uniform(-1, 3); self.step = rng.uniform(0.5, 2.0)
        self.floor = m['pref'] * rng.uniform(0.15, 0.5)
        self.fixed = m['pref'] * rng.uniform(0.6, 1.6)
        if raw_paths is not None:
            scale = m['pref'] * rng.uniform(0.8, 1.6) / np.median(np.concatenate(raw_paths))
            self.paths = [np.clip(x * scale, 0.5, None) for x in raw_paths]

    def price(self, s, t, my_last):
        k, m = self.kind, self.m
        if k == 'replay':
            return float(self.paths[(s - 1) % len(self.paths)][t - 1])
        if k == 'fixed':
            return float(self.fixed)
        start = m['pref'] * 1.3
        if t == 1 or my_last is None:
            if k == 'kickass' and s > 50:
                return float(m['pref'] * self.rng.uniform(0.3, 0.6))
            return float(start)
        if k == 'follower':
            return float(max(0.5, my_last + self.off))
        if k == 'undercutter':
            return float(max(self.floor, my_last - self.step))
        if k == 'kickass':
            return float(max(0.5, my_last + (1.7 if s <= 50 else 0.2)))


def run_competition(algo_path, m, opp, n_seasons, rng):
    algo = sim2.load_algo(algo_path)
    dump, res, tmax = None, [], 0.0
    for s in range(1, n_seasons + 1):
        cap = ccap = 80
        mp, cp, dm = [], [], []
        rev = 0.0
        for t in range(1, 102):
            hp = None if t == 1 else np.array([mp, cp])
            hd = None if t == 1 else np.array(dm)
            t0 = time.perf_counter()
            price, dump = algo.p(s, t, hp, hd, ccap > 0, dump)
            tmax = max(tmax, time.perf_counter() - t0)
            if t == 101:
                break
            if price is None or not np.isfinite(price) or price <= 0:
                price = mp[-1] if mp else 30.0
            pc = opp.price(s, t, mp[-1] if mp else None)
            d = min(cap, rng.poisson(sim2.lam(price, pc, t, m, ccap > 0))) if cap > 0 else 0
            if ccap > 0:
                ccap -= min(ccap, rng.poisson(sim2.lam(pc, price, t, m, cap > 0)))
            cap -= d; rev += d * price
            mp.append(price); cp.append(pc); dm.append(d)
        res.append((rev, 80 - cap))
    return res, tmax


def evaluate(algo_path, paths, n_comp=25, n_seasons=60, seed=0, kinds=None):
    algo_path = os.path.abspath(algo_path)
    by = {}
    for o, cid, pr in paths:
        by.setdefault(cid, []).append(pr)
    cids = sorted(by)
    cwd = os.getcwd(); os.chdir(tempfile.mkdtemp())
    rows = []
    try:
        for k in range(n_comp):
            mrng = np.random.default_rng(seed * 1000 + k)
            m = draw_market(mrng)
            kind = (kinds or TYPES)[k % len(kinds or TYPES)]
            opp = Opp(kind, m, np.random.default_rng(seed * 50 + k), by[cids[mrng.integers(len(cids))]])
            res, tmax = run_competition(algo_path, m, opp, n_seasons, np.random.default_rng(seed * 7 + k))
            for i, (rev, sold) in enumerate(res):
                rows.append(dict(comp=k, kind=kind, eps1=round(m['pref'] / 1.2, 1), season=i + 1, rev=rev, sold=sold, tmax=tmax))
    finally:
        os.chdir(cwd)
    return pd.DataFrame(rows)
