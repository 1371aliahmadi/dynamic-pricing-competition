# v2b — OLS demand model + grid search (week-3 course task)

**Course topics:** demand estimation by linear regression, OLS, revenue optimisation.

**Idea:**
1. One linear model per 20-day window: `demand = b0 + b1·price + b2·rival_price`,
   fitted by OLS on this competition's own data (stored in `information_dump`), refitted
   every 10 days, with a small ridge pull towards the course's pooled fit and `b1 ≤ −0.001`.
2. For every price on a $1–$150 grid ($0.50 steps):
   expected revenue = price × min(seats left, Σ predicted sales over the remaining days).
3. Pick the best price, add ±5% noise so the regression keeps learning.

Implemented as the week-3 task; tested only in my simulators (not uploaded).
In sim3 it beat v2 in most markets — see the [benchmark](../../README.md#simulator-benchmark).

**Limits:** a straight line predicts negative sales at high prices (8% of predictions in my
out-of-sample check) and cannot express "being cheaper than the rival" as a jump. → v3.
