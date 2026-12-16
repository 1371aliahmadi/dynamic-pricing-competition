"""Local DPC duopoly simulator.

Demand model (fitted by Poisson regression on our results, see fit in notebook):
  lambda(p, pc, t) = exp(a_t + b*p + c*pc + d*[p<pc] + e*[p==pc])     competitor has capacity
  lambda_mono(p, t) = exp(a_t + b*p + c*PC_MONO + m)                  competitor sold out
Each season draws random multipliers so the algo is tested on demand it was NOT tuned on.
Opponent: replays a real recorded opponent price path; opponent stock is simulated with the
same demand model (roles swapped) so opponent stockouts happen realistically.
"""
import importlib.util, os, sys, tempfile, time
import numpy as np, pandas as pd

A_T = {20: 0.0, 40: 0.17, 60: 0.34, 80: 0.41, 90: 0.53, 100: 0.44}
BASE = dict(a=-0.31, b=-0.0335, c=0.0139, d=0.56, e=0.31, pc_mono=60.0, m=0.0)


def a_t(t):
    for k in sorted(A_T):
        if t <= k:
            return A_T[k]
    return A_T[100]


def lam(p, pc, t, prm, comp_cap):
    if comp_cap:
        x = prm['a'] + a_t(t) + prm['b'] * p + prm['c'] * pc
        if p < pc - 0.01:
            x += prm['d']
        elif abs(p - pc) <= 0.01:
            x += prm['e']
    else:
        x = prm['a'] + a_t(t) + prm['b'] * p + prm['c'] * prm['pc_mono'] + prm['d'] + prm['m']
    return float(np.exp(x))


def draw_params(rng):
    prm = dict(BASE)
    prm['a'] += rng.normal(0, 0.3)          # market size varies by season
    prm['b'] *= rng.uniform(0.75, 1.3)      # price sensitivity varies by season
    prm['c'] *= rng.uniform(0.6, 1.4)
    return prm


def load_algo(path):
    spec = importlib.util.spec_from_file_location("algo_%d" % abs(hash(path)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_opponent_paths(csvs):
    df = pd.concat([pd.read_csv(f) for f in csvs])
    df = df.sort_values(['competition_id', 'selling_season', 'selling_period'])
    paths = []
    for (cid, s), g in df.groupby(['competition_id', 'selling_season']):
        pr = g.price_competitor.values[:100]
        if len(pr) == 100:
            paths.append((g.competitor_id.iloc[0], pr))
    return paths


def run_season(algo, opp_prices, prm, rng, season, dump):
    cap, ccap = 80, 80
    my_p, comp_p, dem = [], [], []
    rev = 0.0
    tmax = 0.0
    for t in range(1, 102):
        hist_p = None if t == 1 else np.array([my_p, comp_p])
        hist_d = None if t == 1 else np.array(dem)
        t0 = time.perf_counter()
        price, dump = algo.p(season, t, hist_p, hist_d, ccap > 0, dump)
        tmax = max(tmax, time.perf_counter() - t0)
        if t == 101:
            break
        if price is None or not np.isfinite(price) or price <= 0:
            price = my_p[-1] if my_p else 50.0
        pc = float(opp_prices[t - 1])
        d = 0
        if cap > 0:
            d = min(cap, rng.poisson(lam(price, pc, t, prm, ccap > 0)))
        if ccap > 0:
            dc = min(ccap, rng.poisson(lam(pc, price, t, prm, cap > 0)))
            ccap -= dc
        cap -= d
        rev += d * price
        my_p.append(price); comp_p.append(pc); dem.append(d)
    return rev, 80 - cap, dump, tmax


def evaluate(algo_path, paths, n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    cwd = os.getcwd()
    tmp = tempfile.mkdtemp()
    os.chdir(tmp)  # algos may write duopoly_feedback.data
    try:
        algo = load_algo(algo_path)
        rows = []
        dump = None
        for k, i in enumerate(idx):
            opp, pr = paths[i]
            prm = draw_params(np.random.default_rng(seed * 100000 + int(i)))
            srng = np.random.default_rng(seed * 7 + int(i))
            rev, sold, dump, tmax = run_season(algo, pr, prm, srng, (k % 100) + 1, dump)
            rows.append(dict(opp=opp, rev=rev, sold=sold, tmax=tmax))
    finally:
        os.chdir(cwd)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    paths = load_opponent_paths(sys.argv[2:]) if len(sys.argv) > 2 else None
    r = evaluate(os.path.abspath(sys.argv[1]), paths)
    print(r.describe())
