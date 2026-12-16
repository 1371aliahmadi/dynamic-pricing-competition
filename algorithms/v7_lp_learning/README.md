# v7 — Learning approach with linear programming (new, after the course)

**Course topics:** "A learning approach to dynamic pricing using nonlinear and linear
optimization" (after Bertsimas & Perakis), LAD regression as an LP, Lagrangian relaxation / KKT.

**How it works** (the four steps of the lecture)
1. **Demand with time-varying coefficients** — one `(b0, b1, b2)` per 10-day block, estimated by
   least absolute deviations as a linear program (HiGHS via `scipy.optimize.linprog`), with
   `|b_k − b_{k+1}| ≤ δ` (coefficients change slowly) and sign restrictions.
   Daily sales are small counts with median 0 or 1, so plain LAD is biased. I first average each
   block's observations in 8 price bins and solve a *weighted* LAD on the bin means.
2. **Extrapolate** — the block coefficients are the forecast for each remaining day.
3. **Rival model** — `rival_t = u + w·my_{t−1}`, again an LAD linear program. Follower if
   `w > 0.4` and the fit explains more than 40% of the deviation, otherwise his seasonal profile.
4. **Plan all remaining prices at once** under the capacity constraint
   `max Σ p_t d_t(p_t)  s.t. Σ d_t(p_t) ≤ seats`. With linear demand each day has the closed form
   `p_t = μ/2 − A_t/(2B_t)`; the seat price `μ` is found by bisection (μ = 0 if capacity is slack).

**Status:** tested in my simulators only. Close to v6 overall; strongest against rivals that do
not react, but it sells fewer seats (it prefers price to volume). Slowest call ≈ 0.3 s (the LP at
the start of each season).
