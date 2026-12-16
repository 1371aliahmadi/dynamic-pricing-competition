# v6 — Stochastic dynamic programming (new, after the course)

**Course topics:** dynamic programming, Bellman equation, value function over time and free
capacity, bid prices; time-series forecasting of the rival.

**Why:** v3–v5 choose the price with the capacity rule `price × min(seats, expected sales)`.
That treats demand as certain, so it ignores the risk of empty seats and of selling out early.

**How it works**
1. **Learn** the demand model of this competition exactly as v5 (Poisson, MAP, Newton) and the
   rival's reaction model.
2. **Forecast the rival** for each remaining day: his exponentially weighted average price on
   that day in past seasons (seasonal-naive forecast); for a follower, his reaction to my price.
3. **Solve the Bellman equation** backwards from day 100 (re-solved every 10 days):

   `V_t(x) = max_p E_k[ p·min(k, x) + V_{t+1}(x − min(k, x)) ]`, with `k ~ Poisson(λ_t(p))`

   `V_t(x)` is the expected future revenue with `x` free seats on day `t`. The recursion is
   vectorised over prices and seat levels (one full solve ≈ 0.05 s).
4. **Price today** = one-step look-ahead with today's real rival price. Against a follower the
   look-ahead assumes he moves to his reaction to my price, so a "free" undercut is not counted.
5. Exploration and zero-sales safety as in v5.

**Status:** tested in my simulators only (written after the competition period).
Best overall result in both simulators (sim2 $2,780, sim3 $2,647 per season); much better than v5 against rivals that do not react, slightly
worse against followers and undercutters — see the [benchmark](../../README.md#simulator-benchmark).
