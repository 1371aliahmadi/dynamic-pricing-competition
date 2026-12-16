"""
DPC duopoly - v7: the course's "learning approach to dynamic pricing" with linear programming.

Source: lecture "A learning approach to dynamic pricing using nonlinear and linear
optimization" (after Bertsimas & Perakis, 2001). The four steps of the lecture:

  1. Estimate my linear demand model with time-varying coefficients
         d = b0_k + b1_k * p + b2_k * p_rival           (k = block of 10 selling days)
     by LEAST ABSOLUTE DEVIATIONS, written as a linear program:
         min  sum_i  w_i e_i
         s.t. -e_i <= d_i - (b0_k + b1_k p_i + b2_k pr_i) <= e_i
              |b_k - b_{k+1}| <= delta          (coefficients change slowly over the season)
              b1_k <= -0.002, b2_k >= 0         (economic sign restrictions)
     solved with HiGHS (scipy.optimize.linprog).
     Daily sales are small counts (mostly 0, 1, 2), so their median is a poor estimate of the
     mean and plain LAD is biased. I therefore first average the observations of each block in
     8 price bins (equal counts) and run a weighted LAD on these bin means (weight = bin size).
  2. Use the fitted block coefficients as the forecast for each remaining day.
  3. Model the rival's price as a linear response to my price, again by an LAD linear program:
         p_rival_t = u + w * p_my_{t-1}
     If the fit is good and w > 0.4, he is treated as a follower (p_rival = u + w*p),
     otherwise I forecast his price by his average price on that day in past seasons.
  4. Optimise all remaining prices at once, with the capacity constraint:
         max  sum_t p_t d_t(p_t)   s.t.  sum_t d_t(p_t) <= seats left
     Lagrangian relaxation: for a seat price mu, each day's problem max (p - mu) d_t(p) has the
     closed form p_t = mu/2 - A_t/(2 B_t)  (d_t = A_t + B_t p). mu is found by bisection so that
     expected sales fit the seats left (mu = 0 if capacity does not bind). Today's price = p_t.
     This is the KKT / bid-price view from the nonlinear-optimisation unit.
"""
from typing import Any, Optional, Tuple, Union
import numpy as np

try:
    from scipy.optimize import linprog
except Exception:                                   # pragma: no cover
    linprog = None

CAPACITY, HORIZON = 80, 100
N_BLOCK = 10                                        # 10 blocks of 10 days
PRIOR = np.array([0.31, -0.010, 0.0074])            # pooled OLS fit from the week-3 notebook
DELTA = np.array([0.15, 0.004, 0.003])              # max change of each beta between blocks
KEEP = 1500                                         # observations used in the LP
MIN_OBS = 150


def block(t):
    return min((int(t) - 1) // 10, N_BLOCK - 1)


# ------------------------------------------------------------------ step 1: LAD-LP
def bin_means(T, P, PC, Y, n_bins=8):
    """Average the observations of each block in price bins -> (T, P, PC, Y, weight)."""
    out = []
    k = np.array([block(t) for t in T])
    for b in range(N_BLOCK):
        idx = np.where(k == b)[0]
        if len(idx) < 20:
            continue
        idx = idx[np.argsort(P[idx])]
        for part in np.array_split(idx, min(n_bins, len(idx) // 10)):
            out.append((10 * b + 1, P[part].mean(), PC[part].mean(), Y[part].mean(), len(part)))
    return np.array(out) if out else None


def fit_lad_blocks(T, P, PC, Y):
    """Weighted LAD regression with one beta vector per block and smoothness constraints (LP)."""
    B = bin_means(T, P, PC, Y)
    if B is None or len(B) < 12:
        return None
    T, P, PC, Y, W = B.T
    n = len(Y)
    nb = 3 * N_BLOCK
    # variables: [betas (nb, free), e (n, >=0)]
    c = np.concatenate([np.zeros(nb), W / W.sum()])
    Xb = np.zeros((n, nb))
    k = np.array([block(t) for t in T])
    Xb[np.arange(n), 3 * k] = 1.0
    Xb[np.arange(n), 3 * k + 1] = P
    Xb[np.arange(n), 3 * k + 2] = PC
    E = np.eye(n)
    A1 = np.hstack([-Xb, -E]); b1 = -Y                # y - Xb <= e
    A2 = np.hstack([Xb, -E]); b2 = Y                  # Xb - y <= e
    sm = []
    for j in range(N_BLOCK - 1):
        for m in range(3):
            r = np.zeros(nb + n); r[3 * j + m] = 1; r[3 * (j + 1) + m] = -1
            sm.append((r, DELTA[m])); sm.append((-r, DELTA[m]))
    A3 = np.array([s[0] for s in sm]); b3 = np.array([s[1] for s in sm])
    A = np.vstack([A1, A2, A3]); b = np.concatenate([b1, b2, b3])
    bounds = []
    for _ in range(N_BLOCK):
        bounds += [(-5, 5), (-1.0, -0.002), (0.0, 1.0)]
    bounds += [(0, None)] * n
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if res.status != 0:
        return None
    return res.x[:nb].reshape(N_BLOCK, 3)


# ------------------------------------------------------------------ step 3: rival LP
def fit_rival(MY, PC):
    """LAD fit p_rival_t = u + w * p_my_{t-1}; returns (u, w, quality)."""
    n = len(PC)
    if n < MIN_OBS:
        return None
    c = np.concatenate([[0, 0], np.ones(n)])
    X = np.column_stack([np.ones(n), MY])
    E = np.eye(n)
    A = np.vstack([np.hstack([-X, -E]), np.hstack([X, -E])])
    b = np.concatenate([-PC, PC])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(-300, 300), (0, 1.5)] + [(0, None)] * n, method='highs')
    if res.status != 0:
        return None
    u, w = res.x[:2]
    mad_model = np.mean(np.abs(PC - (u + w * MY)))
    mad_const = np.mean(np.abs(PC - np.median(PC)))
    quality = 1 - mad_model / max(mad_const, 1e-9)
    return dict(u=float(u), w=float(w), follower=bool(w > 0.4 and quality > 0.4))


# ------------------------------------------------------------------ step 4: Lagrangian
def plan_prices(t, seats, betas, rival, profile, pc_now, comp_cap, factor):
    days = np.arange(t, HORIZON + 1)
    bk = np.array([block(d) for d in days])
    b0, b1, b2 = betas[bk, 0], betas[bk, 1], betas[bk, 2]
    if not comp_cap:
        A, B = b0 + b2 * 150.0, b1                     # rival sold out: treat him as very expensive
    elif rival is not None and rival['follower']:
        A, B = b0 + b2 * rival['u'], b1 + b2 * rival['w']
    else:
        f = profile[days] if profile is not None else np.full(len(days), pc_now)
        f = np.where(np.isfinite(f), f, pc_now)
        f[0] = pc_now
        A, B = b0 + b2 * f, b1
    A, B = A * factor, np.minimum(B * factor, -2e-3)

    def prices_for(mu):
        pr = np.clip(mu / 2.0 - A / (2 * B), 1.0, 200.0)
        return pr, np.maximum(0.0, A + B * pr)

    pr, dem = prices_for(0.0)
    if dem.sum() > seats:                              # capacity binds: find the seat price mu
        lo, hi = 0.0, 400.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if prices_for(mid)[1].sum() > seats:
                lo = mid
            else:
                hi = mid
        pr, dem = prices_for(hi)
    return float(pr[0])


def _new_dump():
    return {'T': [], 'P': [], 'PC': [], 'Y': [], 'MY': [], 'RP': [],
            'betas': np.tile(PRIOR, (N_BLOCK, 1)), 'rival': None, 'profile': None,
            'cc': [], 'rng': np.random.default_rng(7)}


def p(current_selling_season: int, selling_period_in_current_season: int,
      prices_historical_in_current_season: Union[np.ndarray, None],
      demand_historical_in_current_season: Union[np.ndarray, None],
      competitor_has_capacity_current_period_in_current_season: bool,
      information_dump: Optional[Any] = None) -> Tuple[float, Any]:
    t, season = selling_period_in_current_season, current_selling_season
    comp_cap = bool(competitor_has_capacity_current_period_in_current_season)
    try:
        dmp = information_dump if isinstance(information_dump, dict) and 'RP' in information_dump else _new_dump()
        if t == 1:
            dmp['cc'] = []
        dmp['cc'].append(comp_cap)
        prices = demand = None
        if t > 1:
            prices = np.asarray(prices_historical_in_current_season, float)
            demand = np.asarray(demand_historical_in_current_season, float)
            cc_y = dmp['cc'][t - 2] if t - 2 < len(dmp['cc']) else True
            if demand[:-1].sum() < CAPACITY and cc_y:
                for k, v in (('T', t - 1), ('P', prices[0, -1]), ('PC', prices[1, -1]), ('Y', demand[-1])):
                    dmp[k].append(v)
            if t > 2 and cc_y:
                dmp['MY'].append(prices[0, -2]); dmp['RP'].append(prices[1, -1])
            for g in (('T', 'P', 'PC', 'Y'), ('MY', 'RP')):
                if len(dmp[g[0]]) > KEEP + 300:
                    for k in g:
                        del dmp[k][:300]

        if t > HORIZON:                                  # season over: update rival profile
            if prices is not None:
                pc = np.full(HORIZON + 2, np.nan); pc[1:len(prices[1]) + 1] = prices[1]
                old = dmp['profile']
                dmp['profile'] = pc if old is None else np.where(np.isfinite(old), 0.7 * old + 0.3 * pc, pc)
            return 50.0, dmp

        # refit at the start of every season (and twice in season 1)
        n = len(dmp['Y'])
        if n >= MIN_OBS and linprog is not None and (t == 1 or (season == 1 and t in (50, 80))):
            bet = fit_lad_blocks(np.array(dmp['T']), np.array(dmp['P']), np.array(dmp['PC']), np.array(dmp['Y']))
            if bet is not None:
                dmp['betas'] = bet
            dmp['rival'] = fit_rival(np.array(dmp['MY']), np.array(dmp['RP']))

        if t == 1:
            seats, pc_now, factor = CAPACITY, 40.0, 1.0
            if dmp['profile'] is not None and np.isfinite(dmp['profile'][1]):
                pc_now = float(dmp['profile'][1])
        else:
            seats = CAPACITY - int(demand.sum())
            pc_now = float(prices[1, -1])
            bt = dmp['betas'][[block(d) for d in range(1, t)]]
            pred = np.maximum(0.0, bt[:, 0] + bt[:, 1] * prices[0] + bt[:, 2] * prices[1]).sum()
            factor = float(np.clip((demand.sum() + 3) / (pred + 3), 0.33, 3.0))
        if seats <= 0:
            return 200.0, dmp
        rival = dmp['rival']
        if rival is not None and rival['follower'] and comp_cap and t > 1:
            pc_now = rival['u'] + rival['w'] * float(prices[0, -1])
        price = plan_prices(t, seats, dmp['betas'], rival, dmp['profile'], pc_now, comp_cap, factor)
        explore = 0.12 * max(0.0, 1.0 - (season - 1) / 15.0) + 0.03
        price *= float(np.exp(dmp['rng'].normal(0, explore)))
        return float(np.clip(round(price, 2), 1.0, 200.0)), dmp
    except Exception:
        try:
            last = float(prices_historical_in_current_season[0, -1])
        except Exception:
            last = 40.0
        return last, information_dump
