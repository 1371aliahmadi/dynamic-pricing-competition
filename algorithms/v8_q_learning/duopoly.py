"""
DPC duopoly - v8: tabular Q-learning (the reinforcement-learning unit of the course).

The course notebook "Dynamic Pricing with Reinforcement Learning" learns a Q-table over
(demand level x {lower, keep, raise price}) with the Bellman update
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a)).
Here the same idea is adapted to the DPC game, where one season = one episode:

  state  s = (time block: 5 blocks of 20 days,
              pace vs a linear booking target: behind / on pace / ahead,
              rival still has seats: yes / no)                         -> 30 states
  action a = my price as a multiple of an anchor price (the rival's last price, or my last
             price when he is sold out): x0.70, 0.85, 0.95, 1.00, 1.10, 1.25, 1.50, 2.00
  reward r = revenue of the day (price x seats sold); gamma = 1 (finite season)
  policy   epsilon-greedy, epsilon decays from 0.30 to 0.02 over the first 60 seasons.

Q-learning needs no demand model at all - it learns which action pays from experience.
The price for this is data: 100 seasons x 100 days = 10,000 steps for 240 Q-values, and the
rival keeps changing. It is included to compare a model-free method with v5-v7.
"""
from typing import Any, Optional, Tuple, Union
import numpy as np

CAPACITY, HORIZON = 80, 100
MULTS = np.array([0.70, 0.85, 0.95, 1.00, 1.10, 1.25, 1.50, 2.00])
ALPHA, GAMMA = 0.10, 1.0


def state_of(t, sold, comp_cap):
    blk = min((t - 1) // 20, 4)
    gap = sold - 0.8 * (t - 1)                   # linear target: 80 seats by day 100
    pace = 0 if gap < -4 else (2 if gap > 4 else 1)
    return (blk * 3 + pace) * 2 + int(comp_cap)


def _new_dump():
    return {'Q': np.zeros((30, len(MULTS))), 'last': None, 'cc': [], 'rng': np.random.default_rng(3)}


def p(current_selling_season: int, selling_period_in_current_season: int,
      prices_historical_in_current_season: Union[np.ndarray, None],
      demand_historical_in_current_season: Union[np.ndarray, None],
      competitor_has_capacity_current_period_in_current_season: bool,
      information_dump: Optional[Any] = None) -> Tuple[float, Any]:
    t, season = selling_period_in_current_season, current_selling_season
    comp_cap = bool(competitor_has_capacity_current_period_in_current_season)
    try:
        dmp = information_dump if isinstance(information_dump, dict) and 'Q' in information_dump else _new_dump()
        Q = dmp['Q']
        sold = 0
        if t > 1:
            prices = np.asarray(prices_historical_in_current_season, float)
            demand = np.asarray(demand_historical_in_current_season, float)
            sold = int(demand.sum())
            if dmp['last'] is not None:                       # Bellman update for yesterday
                s0, a0 = dmp['last']
                r = float(prices[0, -1] * demand[-1])
                done = t > HORIZON or sold >= CAPACITY
                target = r + (0.0 if done else GAMMA * Q[state_of(t, sold, comp_cap)].max())
                Q[s0, a0] += ALPHA * (target - Q[s0, a0])
        if t > HORIZON:
            dmp['last'] = None
            return 50.0, dmp
        if sold >= CAPACITY:
            dmp['last'] = None
            return 200.0, dmp
        if t == 1:
            anchor = 40.0 if dmp.get('anchor0') is None else dmp['anchor0']
        else:
            anchor = float(prices[1, -1]) if comp_cap else float(prices[0, -1])
            if t == 2:
                dmp['anchor0'] = float(prices[1, -1])
        s = state_of(t, sold, comp_cap)
        eps = max(0.02, 0.30 * (1 - (season - 1) / 60.0))
        if dmp['rng'].random() < eps:
            a = int(dmp['rng'].integers(len(MULTS)))
        else:
            q = Q[s]
            a = int(dmp['rng'].choice(np.flatnonzero(q == q.max())))
        dmp['last'] = (s, a)
        return float(np.clip(round(anchor * MULTS[a], 2), 1.0, 200.0)), dmp
    except Exception:
        return 40.0, information_dump
