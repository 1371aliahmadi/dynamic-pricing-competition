"""
DPC duopoly - v6: stochastic dynamic programming on top of v5's online learning.

Why: v3-v5 chose the price with the "capacity rule" (price x min(seats left, expected sales)).
That rule treats demand as deterministic, so it ignores the risk of unsold seats and of selling
out too early. The course's Dynamic Programming unit (Bellman equation, value function over
time and free capacity) fixes exactly this.

What v6 does every day:
  1. Learn the demand model for THIS competition, exactly as v5:
        sales/day ~ Poisson( exp(a + time_t + b*p + c*p_rival + d*[p < p_rival]) )
     (MAP Poisson regression by Newton's method; a, b, d learned, the rest fixed priors)
     plus v5's least-squares model of how the rival reacts to my price.
  2. Forecast the rival's price for every remaining day: his average price on that day over
     the last seasons (seasonal-naive forecast), or - if he follows me - his reaction to my price.
  3. Solve the Bellman equation backwards from day 100:
        V_t(x) = max_p  E_k[ p * min(k, x) + V_{t+1}(x - min(k, x)) ],   k ~ Poisson(lambda_t(p))
     V_t(x) = expected future revenue with x free seats at the start of day t.
     The table is re-solved every 10 days with the latest model.
  4. Today's price = one-step look-ahead with today's real rival price:
        argmax_p E_k[ p * min(k, x) + V_{t+1}(x - min(k, x)) ]
     The marginal value of a seat, V_{t+1}(x) - V_{t+1}(x-1), acts as a bid price.
  5. Same exploration (fading out) and zero-sales safety as v5.
"""
from typing import Any, Optional, Tuple, Union
import pickle
import numpy as np

CAPACITY, HORIZON = 80, 100

# ---- prior (pooled fit on all runs Oct 7-19) ------------------------------------
A0, B0, D0 = -0.52, -0.0362, 0.67
C_COMP, E_TIE = 0.0148, 0.06
MONO_RATIO, K_MONO = 0.76, 1.056
SD_A, SD_LOGB, SD_D = 1.0, 1.0, 0.5
TIME_EFFECT = np.array([0.0] + [0.0 if t <= 20 else 0.23 if t <= 40 else 0.39 if t <= 60
                                else 0.48 if t <= 80 else 0.53 if t <= 90 else 0.36
                                for t in range(1, HORIZON + 2)])
PRICE_GRID = np.round(np.exp(np.linspace(np.log(1.0), np.log(200.0), 220)), 2)
PRIOR_N = 3.0
KEEP = 6000          # observations kept for the demand fit
REACT_WIN = 1500     # observations used for the rival-reaction fit


# ================================ demand model ===================================
def log_rate(p, pc, t, cc, a, b, d):
    """log(expected sales per day). p, pc, t, cc broadcast against each other."""
    p = np.asarray(p, float); pc = np.asarray(pc, float)
    cheaper = (p < pc - 0.01).astype(float)
    tie = (np.abs(p - pc) <= 0.01).astype(float)
    duo = a + TIME_EFFECT[t] + b * p + C_COMP * pc + d * cheaper + E_TIE * tie
    mono = a + TIME_EFFECT[t] + b * MONO_RATIO * p + K_MONO
    return np.where(cc, duo, mono)


def fit_abd(P, PC, T, CC, Y, th):
    """MAP fit of (a, log|b|, d) by Newton's method."""
    a, lb, d = th
    cheaper = ((P < PC - 0.01) & CC).astype(float)
    tie = ((np.abs(P - PC) <= 0.01) & CC).astype(float)
    pm = np.where(CC, P, P * MONO_RATIO)
    known = TIME_EFFECT[T] + np.where(CC, C_COMP * PC + E_TIE * tie, K_MONO)
    prior_mean = np.array([A0, np.log(-B0), D0])
    prior_prec = np.array([1 / SD_A ** 2, 1 / SD_LOGB ** 2, 1 / SD_D ** 2])
    for _ in range(10):
        b = -np.exp(lb)
        eta = np.clip(a + b * pm + d * cheaper + known, -20, 5)
        mu = np.exp(eta)
        r = Y - mu
        X = np.vstack([np.ones_like(P), b * pm, cheaper])          # d eta / d theta
        th_v = np.array([a, lb, d])
        g = X @ r - prior_prec * (th_v - prior_mean)
        H = (X * mu) @ X.T + np.diag(prior_prec)
        H[1, 1] -= np.sum(r * b * pm)                               # 2nd derivative wrt log|b|
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -1.0, 1.0)
        a, lb, d = a + step[0], lb + step[1], d + step[2]
        lb = float(np.clip(lb, np.log(0.005), np.log(0.6)))
        d = float(np.clip(d, 0.0, 2.0))          # being cheaper never hurts
        if np.max(np.abs(step)) < 1e-4:
            break
    return float(a), float(lb), float(d)


# ============================ rival reaction model ===============================
def fit_reaction(MYP, CPP, CP):
    """comp_t = alpha + beta*my_{t-1} + gamma*comp_{t-1}  (least squares, small ridge)."""
    n = len(CP)
    if n < 150:
        return None
    X = np.column_stack([np.ones(n), MYP, CPP])
    y = np.asarray(CP)
    XtX = X.T @ X + np.diag([1e-6, 1e-3, 1e-3]) * n
    coef = np.linalg.solve(XtX, X.T @ y)
    resid = y - X @ coef
    r2 = 1 - resid.var() / max(y.var(), 1e-9)
    alpha, beta, gamma = coef
    is_follower = bool(beta > 0.5 and beta > gamma and r2 > 0.5)
    return dict(alpha=float(alpha), beta=float(beta), gamma=float(np.clip(gamma, 0.0, 0.8)),
                r2=float(r2), follower=is_follower)


# ============================ dynamic programming ================================
DP_GRID = np.round(np.exp(np.linspace(np.log(1.0), np.log(200.0), 70)), 2)
K_MAX = 40                     # sales above this per day have negligible probability


def poisson_table(lam):
    """P(k) for k = 0..K_MAX-1 for every rate in lam (shape n x K_MAX), log-space for stability."""
    lam = np.maximum(np.asarray(lam, float), 1e-9)
    k = np.arange(K_MAX)
    logf = np.cumsum(np.log(np.maximum(k, 1)))
    return np.exp(k[None, :] * np.log(lam)[:, None] - lam[:, None] - logf[None, :])


_XS = np.arange(CAPACITY + 1)
_KS = np.arange(K_MAX)
_IDX = _XS[:, None] - _KS[None, :]                       # x - k
_MASK = (_IDX > 0).astype(float)                         # only k < x  (k = x is the sell-out case)
_IDX = np.clip(_IDX, 0, CAPACITY)


def q_values(prices, lam, v_next):
    """Expected revenue today + value tomorrow, for every price (rows) and seat level x (cols):
        Q(p, x) = sum_{k<x} P(k) (p k + V(x-k))  +  P(D >= x) (p x + V(0))"""
    P = poisson_table(lam)                                   # (n, K)
    cum_p = np.cumsum(P, axis=1)
    cum_pk = np.cumsum(P * _KS, axis=1)
    xm1 = np.clip(_XS - 1, 0, K_MAX - 1)
    below = np.where(_XS[None, :] >= 1, cum_p[:, xm1], 0.0)          # P(D < x) = P(D <= x-1)
    sales_below = np.where(_XS[None, :] >= 1, cum_pk[:, xm1], 0.0)   # sum_{k<x} k P(k)
    future_below = P @ (v_next[_IDX] * _MASK).T                       # sum_{k<x} P(k) V(x-k)
    p_ge = 1.0 - below
    prices = np.asarray(prices, float)[:, None]
    return prices * sales_below + future_below + p_ge * (prices * _XS[None, :] + v_next[0])


def rival_forecast(dmp, t_days, react, pc_now, my_grid):
    """Expected rival price on each future day, for each of my candidate prices: (n_days, n_prices)."""
    if react is not None and react['follower']:
        steady = np.clip((react['alpha'] + react['beta'] * my_grid) / (1 - react['gamma']), 0.5, 300.0)
        return np.repeat(steady[None, :], len(t_days), axis=0)
    prof = dmp.get('rival_profile')
    if prof is not None:
        f = prof[t_days]
        f = np.where(np.isfinite(f), f, pc_now)
    else:
        f = np.full(len(t_days), pc_now)
    return np.repeat(f[:, None], len(my_grid), axis=1)


def solve_dp(dmp, t0, comp_cap, a, b, d, factor, react, pc_now):
    """Backward induction for days t0..HORIZON; returns {t: V_t} with V_{HORIZON+1} = 0."""
    days = np.arange(t0, HORIZON + 1)
    pcs = rival_forecast(dmp, days, react, pc_now, DP_GRID)
    V = {HORIZON + 1: np.zeros(CAPACITY + 1)}
    for i in range(len(days) - 1, -1, -1):
        t = int(days[i])
        lam = factor * np.exp(log_rate(DP_GRID, pcs[i], t, comp_cap, a, b, d))
        q = q_values(DP_GRID, lam, V[t + 1])
        V[t] = q.max(axis=0)
    return V


def update_rival_profile(dmp, prices):
    """Seasonal-naive forecast of the rival: exponentially weighted mean price per day."""
    pc = np.full(HORIZON + 2, np.nan)
    pc[1:len(prices[1]) + 1] = prices[1]
    old = dmp.get('rival_profile')
    if old is None:
        dmp['rival_profile'] = pc
    else:
        dmp['rival_profile'] = np.where(np.isfinite(old) & np.isfinite(pc), 0.7 * old + 0.3 * pc,
                                        np.where(np.isfinite(pc), pc, old))


def _new_dump():
    return {'P': [], 'PC': [], 'T': [], 'CC': [], 'Y': [],
            'MYP': [], 'CPP': [], 'CP': [],
            'th': (A0, float(np.log(-B0)), D0), 'react': None, 'V': None, 'rival_profile': None,
            'cc_season': [], 'zero_run': 0, 'rng': np.random.default_rng(12345)}


def p(
    current_selling_season: int,
    selling_period_in_current_season: int,
    prices_historical_in_current_season: Union[np.ndarray, None],
    demand_historical_in_current_season: Union[np.ndarray, None],
    competitor_has_capacity_current_period_in_current_season: bool,
    information_dump: Optional[Any] = None,
) -> Tuple[float, Any]:
    t = selling_period_in_current_season
    season = current_selling_season
    comp_cap = bool(competitor_has_capacity_current_period_in_current_season)
    try:
        dmp = information_dump if isinstance(information_dump, dict) and 'rival_profile' in information_dump else _new_dump()

        # ---- 1. store yesterday's observation (as v5) -----------------------------------
        if t == 1:
            dmp['cc_season'] = []
            dmp['zero_run'] = 0
        dmp['cc_season'].append(comp_cap)
        prices = demand = None
        if t > 1 and prices_historical_in_current_season is not None:
            prices = np.asarray(prices_historical_in_current_season, dtype=float)
            demand = np.asarray(demand_historical_in_current_season, dtype=float)
            cc_y = dmp['cc_season'][t - 2] if t - 2 < len(dmp['cc_season']) else True
            if demand[:-1].sum() < CAPACITY:
                dmp['P'].append(prices[0, -1]); dmp['PC'].append(prices[1, -1]); dmp['T'].append(t - 1)
                dmp['CC'].append(cc_y); dmp['Y'].append(demand[-1])
            if t > 2 and cc_y:
                dmp['MYP'].append(prices[0, -2]); dmp['CPP'].append(prices[1, -2]); dmp['CP'].append(prices[1, -1])
            dmp['zero_run'] = dmp['zero_run'] + 1 if demand[-1] == 0 else 0
            for k, lim in (('P', KEEP), ('MYP', REACT_WIN)):
                if len(dmp[k]) > lim + 500:
                    group = ('P', 'PC', 'T', 'CC', 'Y') if k == 'P' else ('MYP', 'CPP', 'CP')
                    for kk in group:
                        del dmp[kk][:500]

        if t > HORIZON:                                          # day 101: season is over
            if prices is not None:
                update_rival_profile(dmp, prices)
            return 50.0, dmp

        # ---- 2. learn demand and rival reaction (as v5) ---------------------------------
        n = len(dmp['Y'])
        refit = n >= 10 and (t % 5 == 1 or n < 300)
        if refit:
            dmp['th'] = fit_abd(np.array(dmp['P']), np.array(dmp['PC']), np.array(dmp['T']),
                                np.array(dmp['CC'], dtype=bool), np.array(dmp['Y']), dmp['th'])
        if t == 1 or (t % 10 == 1 and len(dmp['CP']) >= 150):
            dmp['react'] = fit_reaction(np.array(dmp['MYP']), np.array(dmp['CPP']), np.array(dmp['CP']))
        a, lb, d = dmp['th']
        b = -np.exp(lb)
        react = dmp['react'] if t > 1 else None

        if t == 1:
            pc, seats, factor, my_last = 1.0 / -b, CAPACITY, 1.0, 1.0 / -b
        else:
            pc = float(prices[1, -1]); my_last = float(prices[0, -1])
            seats = CAPACITY - int(demand.sum())
            ccs = dmp['cc_season']
            lr = log_rate(prices[0], prices[1], np.arange(1, len(demand) + 1),
                          np.array([ccs[i] if i < len(ccs) else True for i in range(len(demand))]), a, b, d)
            factor = float(np.clip((demand.sum() + PRIOR_N) / (np.exp(lr).sum() + PRIOR_N), 0.33, 3.0))
        if seats <= 0:
            return 200.0, dmp

        # ---- 3. value function (re-solved every 5 days) ---------------------------------
        if dmp['V'] is None or t % 10 == 1 or (t + 1) not in dmp['V']:
            dmp['V'] = solve_dp(dmp, t + 1 if t < HORIZON else HORIZON + 1, comp_cap, a, b, d, factor, react, pc) \
                if t < HORIZON else {HORIZON + 1: np.zeros(CAPACITY + 1)}
        v_next = dmp['V'][t + 1]

        # ---- 4. today's price: one-step look-ahead with today's rival price ------------
        cands = PRICE_GRID
        if react is not None and react['follower'] and comp_cap:
            # a follower answers whatever level I set: price today as if he had already
            # moved to his reaction to my price (the same assumption as inside the DP).
            # Otherwise the look-ahead sees a "free" undercut today and starts a price war.
            pc_today = np.clip((react['alpha'] + react['beta'] * cands) / (1 - react['gamma']), 0.5, 300.0)
        else:
            pc_today = pc
            if comp_cap and pc > 1.0:
                cands = np.concatenate([PRICE_GRID, [pc - 0.01]])
        lam = factor * np.exp(log_rate(cands, pc_today, t, comp_cap, a, b, d))
        q = q_values(cands, lam, v_next)[:, seats]
        price = float(cands[np.argmax(q)])

        # ---- 5. explore (fades out) / safety (as v5) -----------------------------------
        explore = 0.15 * max(0.0, 1.0 - (season - 1) / 15.0) + 0.03
        price *= float(np.exp(dmp['rng'].normal(0, explore)))
        if t > 1 and dmp['zero_run'] >= 6:
            price = min(price, float(prices[0, -1]) * 0.88)
        return float(np.clip(round(price, 2), 0.5, 200.0)), dmp
    except Exception:
        try:
            last = float(prices_historical_in_current_season[0, -1])
        except Exception:
            last = 30.0
        return last, information_dump
