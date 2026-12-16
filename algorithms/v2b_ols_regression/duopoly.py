"""
Course-style pricing algorithm (Week 3 task 4): OLS demand model per time window, learned
online for THIS competition, then price optimisation by grid search.

Demand model (W3 notebook / blackboard):  demand = beta0 + beta1 * price + beta2 * comp_price
  * one model per time window: days 1-20, 21-40, 41-60, 61-80, 81-100   (task 1)
  * fitted only on this competition's own data, collected in information_dump (task 2)
  * until a window has enough data (>= 40 rows) a pooled prior model is used
Price choice: for every price on a grid ($1-$150): predicted sales for the rest of the season
  = sum over remaining days of max(0, model prediction)  (competitor assumed at his last price);
  revenue = price * min(seats left, predicted sales)  -> take the best (capacity rule, A6).
"""
from typing import Any, Optional, Tuple, Union
import numpy as np

CAPACITY, HORIZON = 80, 100
WINDOWS = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 100)]
PRIOR = np.array([0.31, -0.010, 0.0074])          # W3 notebook fit: intercept, own price, comp price
PRICE_GRID = np.arange(1.0, 150.5, 0.5)
MIN_ROWS = 40


def window_of(t):
    return min((t - 1) // 20, 4)


def fit_ols(P, PC, Y):
    """OLS with a little ridge towards the prior so tiny samples don't explode."""
    X = np.column_stack([np.ones(len(P)), P, PC])
    lam = np.diag([1.0, 50.0, 50.0])                 # small pull towards the prior
    beta = np.linalg.solve(X.T @ X + lam, X.T @ Y + lam @ PRIOR)
    if beta[1] > -0.001:                             # demand must fall with own price
        beta[1] = -0.001
    return beta


def p(current_selling_season: int, selling_period_in_current_season: int,
      prices_historical_in_current_season: Union[np.ndarray, None],
      demand_historical_in_current_season: Union[np.ndarray, None],
      competitor_has_capacity_current_period_in_current_season: bool,
      information_dump: Optional[Any] = None) -> Tuple[float, Any]:
    t = selling_period_in_current_season
    comp_cap = bool(competitor_has_capacity_current_period_in_current_season)
    try:
        if not isinstance(information_dump, dict):
            information_dump = {'data': [[] for _ in WINDOWS], 'betas': [PRIOR.copy() for _ in WINDOWS],
                                'cc': [], 'rng': np.random.default_rng(1)}
        dmp = information_dump
        if t == 1:
            dmp['cc'] = []
        dmp['cc'].append(comp_cap)
        if t > HORIZON:
            return 50.0, dmp
        if t == 1:
            return 40.0, dmp

        prices = np.asarray(prices_historical_in_current_season, float)
        demand = np.asarray(demand_historical_in_current_season, float)
        # store yesterday (only if both could sell: blackboard case 1)
        if demand[:-1].sum() < CAPACITY and dmp['cc'][t - 2]:
            w = window_of(t - 1)
            dmp['data'][w].append((prices[0, -1], prices[1, -1], demand[-1]))
            if len(dmp['data'][w]) > 3000:
                del dmp['data'][w][:500]
        # refit the current window's model every 10 days
        w = window_of(t)
        if t % 10 == 2 and len(dmp['data'][w]) >= MIN_ROWS:
            arr = np.array(dmp['data'][w])
            dmp['betas'][w] = fit_ols(arr[:, 0], arr[:, 1], arr[:, 2])

        seats = CAPACITY - int(demand.sum())
        if seats <= 0:
            return 150.0, dmp
        pc = float(prices[1, -1]) if comp_cap else 150.0      # rival sold out: treat as very expensive
        days = np.arange(t, HORIZON + 1)
        pred = np.zeros(len(PRICE_GRID))
        for d in days:
            b = dmp['betas'][window_of(d)]
            pred += np.maximum(0.0, b[0] + b[1] * PRICE_GRID + b[2] * pc)
        rev = PRICE_GRID * np.minimum(seats, pred)
        price = float(PRICE_GRID[np.argmax(rev)])
        price *= float(np.exp(dmp['rng'].normal(0, 0.05)))     # small exploration so OLS can learn
        return float(np.clip(round(price, 2), 1.0, 150.0)), dmp
    except Exception:
        return 40.0, information_dump
