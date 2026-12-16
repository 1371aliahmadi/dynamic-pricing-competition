# v5 — Reaction-aware pricing (models the rival)

**Course topics:** pricing strategies and price-matching spirals, least squares, simple
leader–follower (Stackelberg) reasoning.

**What v5 adds to v4**
1. Learns the *cheaper bonus* `d` per competition together with `a` and `b`
   (MAP Poisson regression, prior 0.67 ± 0.5, `d` clipped to [0, 2]).
2. Learns how the rival reacts: `rival_t = α + β·my_{t−1} + γ·rival_{t−1}` (least squares on
   the last 1,500 observations, refitted every 10 days).
   Follower if `β > 0.5`, `β > γ` and `R² > 0.5`.
3. Against a follower, undercutting buys nothing: for each candidate price `p` the rival is
   expected to settle at `(α + β·p)/(1 − γ)`, and the optimiser picks the best price *level*.

**Tested on the competition platform** (5 nightly runs, 111 competitions):

| Run | Competitions | Revenue / season | Seats / season | Seasons sold out |
|---|---|---|---|---|
| 2026-10-31 | 12 | $700 | 26.6 | 0% |
| 2026-11-02 | 18 | $2,510 | 77.4 | 65% |
| 2026-11-04 | 26 | $1,766 | 55.6 | 32% |
| 2026-11-07 | 28 | $2,345 | 65.4 | 48% |
| 2026-11-09 | 27 | $2,305 | 67.6 | 50% |

Markets and rivals change every night, so revenue is not comparable between nights
(31 Oct was a low-demand night for every team).

**Replay check (offline, on the platform data):** the model predicted 3% less demand per season than was really sold;
the rival model is exact for true followers but worse than "price stays the same" for others.

**Known weakness (found when re-running the simulator benchmark):** against rivals that ignore
me and replay a recorded price path, v5 earns 24% less than v4 in sim3 ($3,969 vs $5,253 per
season). My explanation: those prices fall during the season, and so do mine, so the
regression can mistake a non-reacting rival for a follower and give up the cheaper bonus.
→ v6 and v7 do much better against these rivals.
