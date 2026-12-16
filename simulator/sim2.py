"""Simulator v2: competitions with their OWN demand model (like the real DPC).

Each competition draws a market:
  b  (own price coef)   log-uniform in [0.02, 0.28]  -> price where elasticity=1 is 1/|b|: $3.6 .. $50
  c  (comp price coef)  = r_c * |b|,  r_c ~ U(0.25, 0.6)
  d  (cheaper bonus)    ~ U(0.3, 1.0)
  level: a chosen so that, with both at the reference price 1.2/|b|, demand is ~ U(0.5, 1.2) per day
The demand model is identical for all seasons of the competition (as on the platform).
Opponent: a real recorded opponent price path, rescaled to this market's price level.
"""
import importlib.util, os, tempfile, time
import numpy as np, pandas as pd

A_T = np.array([0.0] + [0.0 if t <= 20 else 0.23 if t <= 40 else 0.39 if t <= 60 else 0.48 if t <= 80
                         else 0.53 if t <= 90 else 0.36 for t in range(1, 102)])


def draw_market(rng):
    b = -np.exp(rng.uniform(np.log(0.02), np.log(0.28)))
    c = rng.uniform(0.25, 0.6) * -b
    d = rng.uniform(0.3, 1.0)
    pref = 1.2 / -b
    level = rng.uniform(0.5, 1.2)
    a = np.log(level) - (b + c) * pref - 0.3 - 0.35   # 0.3 ~ avg time effect, 0.35 ~ avg cheaper bonus
    mono = rng.uniform(0.3, 0.9)                     # extra demand when the rival is sold out
    return dict(a=a, b=b, c=c, d=d, mono=mono, pref=pref)


import os as _os
LOGIT = _os.environ.get('DEMAND') == 'logit'


def lam(p, pc, t, m, comp_cap):
    if LOGIT:   # customer choice model: arrivals choose me / competitor / nothing
        beta = -m['b'] * 1.3
        alpha = beta * m['pref'] * 1.1
        arrivals = np.exp(m['a'] + A_T[t] + (m['b'] + m['c']) * m['pref'] + 0.35) * 3.0
        um = np.exp(alpha - beta * p)
        uc = np.exp(alpha - beta * pc) if comp_cap else 0.0
        return float(arrivals * um / (1.0 + um + uc))
    if comp_cap:
        x = m['a'] + A_T[t] + m['b'] * p + m['c'] * pc + (m['d'] if p < pc - 0.01 else (m['d'] / 2 if abs(p - pc) <= 0.01 else 0))
    else:
        x = m['a'] + A_T[t] + m['b'] * p + m['c'] * 2 * m['pref'] + m['d'] + m['mono']
    return float(np.exp(min(x, 3.0)))


def load_algo(path):
    spec = importlib.util.spec_from_file_location("algo_%d" % abs(hash(path + str(time.time()))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_opponent_paths(csvs):
    df = pd.concat([pd.read_csv(f) for f in csvs]).sort_values(['competition_id', 'selling_season', 'selling_period'])
    out = []
    for (cid, s), g in df.groupby(['competition_id', 'selling_season']):
        pr = g.price_competitor.values[:100]
        if len(pr) == 100 and np.median(pr) > 0:
            out.append((g.competitor_id.iloc[0], cid, pr))
    return out


def run_competition(algo_path, market, opp_paths, n_seasons, rng):
    algo = load_algo(algo_path)
    dump = None
    res = []
    tmax = 0.0
    for s in range(1, n_seasons + 1):
        pr = opp_paths[(s - 1) % len(opp_paths)]
        cap, ccap = 80, 80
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
            pc = float(pr[t - 1])
            d = min(cap, rng.poisson(lam(price, pc, t, market, ccap > 0))) if cap > 0 else 0
            if ccap > 0:
                ccap -= min(ccap, rng.poisson(lam(pc, price, t, market, cap > 0)))
            cap -= d
            rev += d * price
            mp.append(price); cp.append(pc); dm.append(d)
        res.append((rev, 80 - cap))
    return res, tmax


def evaluate(algo_path, paths, n_comp=24, n_seasons=40, seed=0):
    algo_path = os.path.abspath(algo_path)
    rng = np.random.default_rng(seed)
    by_opp = {}
    for opp, cid, pr in paths:
        by_opp.setdefault(cid, []).append(pr)
    cids = sorted(by_opp)
    cwd = os.getcwd(); os.chdir(tempfile.mkdtemp())
    rows = []
    try:
        for k in range(n_comp):
            mrng = np.random.default_rng(seed * 1000 + k)
            m = draw_market(mrng)
            cid = cids[mrng.integers(len(cids))]
            raw = by_opp[cid]
            scale = m['pref'] * mrng.uniform(0.8, 1.6) / np.median(np.concatenate(raw))
            opp = [np.clip(x * scale, 0.5, None) for x in raw]
            res, tmax = run_competition(algo_path, m, opp, n_seasons, np.random.default_rng(seed * 7 + k))
            for i, (rev, sold) in enumerate(res):
                rows.append(dict(comp=k, eps1=round(m['pref'] / 1.2, 1), season=i + 1, rev=rev, sold=sold, tmax=tmax))
    finally:
        os.chdir(cwd)
    return pd.DataFrame(rows)
