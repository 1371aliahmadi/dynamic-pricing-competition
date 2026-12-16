# v2 — Booking-curve pacing controller

**Course topics:** booking curves, capacity utilisation, target curves (week 2).

**Idea:** a *target curve* says how many seats I should have sold by each day (built from the
best 20% of past seasons, e.g. day 50 → 32 seats). Each day I compare it with my real
*booking curve* and steer the price like a thermostat:

| Situation (gap = sold − target) | Price |
|---|---|
| behind (gap < −2) | undercut the rival by $0.8 + $0.3·min(\|gap\|, 10), floor $12 |
| ahead (gap > 2) | rival + $1.5 + $0.5·min(gap, 10), at least my last price + $1, cap $85 |
| on pace | match the rival, between $18 and $42 |
| rival sold out | monopoly prices $55 / $68 / $78 depending on the pace |
| after day 85 | clearance prices for unsold seats |

**Tested on the competition platform:**

| Run | Competitions | Revenue / season | Seats / season | Seasons sold out |
|---|---|---|---|---|
| 2026-10-17 | 7 | $2,955 | 72.2 | 71% |
| 2026-10-19 | 5 | $2,320 | 66.3 | 40% |

8 of 12 competitions went well (about 3 seats away from the target on average).

**What failed:** the fixed dollar amounts. In cheap markets ($55 "monopoly" prices, an $18 floor)
and against a rival that always undercut me, the rules could not adapt — they have no idea how
buyers react to price. → v2b/v3 add a demand model.
