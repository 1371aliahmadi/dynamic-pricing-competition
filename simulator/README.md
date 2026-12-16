# Local simulators

The platform runs only once per night, so every version was first tested offline.
All simulators call the real `p(...)` function of an algorithm exactly like the platform does
(day 1–100 plus the end-of-season call on day 101, with `information_dump` carried over).

| File | Markets | Rival | Purpose |
|---|---|---|---|
| `sim1.py` | one pooled Poisson model, parameters change every season | recorded price paths | first tests (v2 → v3) |
| `sim2.py` | each competition draws its own demand model: price sensitivity log-uniform 0.02–0.28 (best price ≈ $4–$46), cheaper bonus, market size | recorded price paths (does not react) | per-market learning (v4) |
| `sim3.py` | as sim2, down to almost price-insensitive markets | 5 kinds: replay, fixed, follower, undercutter, follower that turns aggressive in season 51 | rival modelling (v5 →) |

```bash
python simulator/benchmark.py                 # all algorithms, sim2 + sim3 (~15 min on 2 cores)
python simulator/benchmark.py --sim sim3 v6_dynamic_programming
```

**Caveat:** the simulated demand is Poisson with the same structure that v3–v6 assume, so the
simulators favour those versions. They are for comparing ideas, not for predicting platform revenue.
