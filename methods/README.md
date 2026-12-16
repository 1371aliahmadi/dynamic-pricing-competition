# Course methods — runnable demos

Each script is short, runs in seconds and saves a figure to `docs/figures/`.
They use `data/sample_competitions.csv`: two real competitions from the platform
(100 seasons × 100 days each, rival anonymised) — one rival that ignores me, one that follows me.

| Script | Method | Used in |
|---|---|---|
| `m01_booking_curve.py` | Booking curve vs target curve, top-20% seasons, 10–90% band | v2 |
| `m02_ols_demand.py` | Linear demand per 20-day window, normal equations, out-of-sample test | v2b |
| `m03_lad_regression_lp.py` | Least absolute deviations as a linear program (HiGHS), vs OLS | v7 |
| `m04_price_optimisation.py` | Optimal price: analytic (dR/dp = 0), grid search, gradient ascent; the capacity lesson (770 vs 828) | v2b–v7 |
| `m05_dynamic_programming.py` | Value function V_t(x), best action, deterministic and stochastic DP | v6 |
| `m06_poisson_demand_mle.py` | Poisson regression by Newton's method | v3–v6 |
| `m07_rival_forecast.py` | Forecasting the rival: naive, AR(1), reaction model, seasonal naive | v5–v7 |
| `m08_q_learning.py` | Tabular Q-learning on a simulated season | v8 |

```bash
cd methods
python m05_dynamic_programming.py
```
