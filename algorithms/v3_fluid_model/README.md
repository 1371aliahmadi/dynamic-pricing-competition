# v3 — Poisson demand model + capacity rule ("fluid" pricing)

**Course topics:** price response functions, capacity-constrained revenue optimisation
(Phillips, *Pricing and Revenue Optimization*, ch. 3), nonlinear regression.

**How it works**
1. **Demand model** — Poisson regression fitted on 270k past periods (all my runs, 7–19 Oct):
   `log(sales/day) = −0.52 + time(t) − 0.0362·p + 0.0148·p_rival + 0.67·[cheaper] + 0.06·[same price]`
   (separate curve when the rival is sold out).
2. **Market factor** — `(seats sold + 3) / (seats predicted + 3)` rescales the model to this season.
3. **Decision** — for 291 prices between $5 and $150:
   expected revenue = price × min(seats left, factor × Σ predicted daily sales). Take the best.

**Tested on the competition platform:** 2026-10-21, 6 competitions, $2,504 per season,
68.2 seats, 57% of seasons sold out.

**What failed:** two markets collapsed (about $600 per season): one pooled model cannot fit every
market. Fitting each competition separately, the price where elasticity = 1 ranged from $3.90 to
$42.70 across 34 competitions. → v4 learns per competition.
