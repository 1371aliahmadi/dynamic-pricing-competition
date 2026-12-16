# v4 — Online learning of the demand curve (MAP Poisson regression)

**Course topics:** learning while pricing, maximum likelihood, Newton's method, exploration.

**What v4 adds to v3**
1. Stores every observation of the competition in `information_dump` (survives all 100 seasons).
2. Every 5 days re-estimates market size `a` and price sensitivity `b` for *this* competition:
   MAP Poisson regression by Newton's method, with the pooled v3 fit as prior.
3. Exploration: ±15% random price noise in season 1, fading to ±3% by season 16.
4. Safety: after 6 days without a sale, −12% per day; price ≤ 3× the rival's.

**Tested on the competition platform:** 2026-10-24, 4 competitions (all against the same
rival), $1,380 per season, 48.6 seats.

**What failed:** a price war. v4 learned the market correctly, but assumed the rival's price is
fixed and kept undercutting him. He followed my price (correlation of his price today with mine
yesterday: 0.91) and both prices spiralled down. → v5 models the rival.
