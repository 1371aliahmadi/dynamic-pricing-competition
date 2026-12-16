# Optimisation through Algorithms — Dynamic Pricing

![tests](https://github.com/1371aliahmadi/optimisation-through-algorithms/actions/workflows/tests.yml/badge.svg)

Nine pricing algorithms for a two-airline revenue-management game. They go from a hand-made
rule to online learning, linear programming, dynamic programming and reinforcement learning,
and together cover the course *Learning Optimization* (MSc Data Science, BHT Berlin, winter
2026/27).
Versions v1–v5 were **tested on the competition platform** against other students' algorithms.
v6–v8 implement the later course topics and were tested in my own simulators.

**Skills shown:** optimisation (LP, nonlinear, dynamic programming), statistical learning
(OLS, LAD, Poisson MLE with Newton's method, MAP priors), online learning, opponent modelling,
reinforcement learning, simulation-based evaluation, Python/NumPy/SciPy, testing and CI.

## The problem

In the **Dynamic Pricing Competition (DPC)** two airlines sell the same flight:

- Each airline has **80 seats** and **100 days** to sell them, and sets one price per day.
- Customers buy from one airline or the other, or not at all.
- One competition is **100 seasons** against the same rival in the same market.
- The demand model is **secret and different in every competition**. Rivals are other
  students' algorithms and change several times a week.
- An algorithm is a single function: `p(season, day, price history, my sales, rival has seats, memory) → price`.
  I only see my own sales, never the rival's.

## The algorithms

| Version | Method | How it was tested | Main lesson |
|---|---|---|---|
| [v1](algorithms/v1_copycat_template) | Course template: copy the rival's price | platform | the rival decides everything; copied prices make regression impossible |
| [v2](algorithms/v2_booking_curve) | **Booking curve vs target curve**: undercut when behind, mark up when ahead | platform | pacing works (71% of seasons sold out on 17 Oct), but fixed dollar rules fail in cheap markets |
| [v2b](algorithms/v2b_ols_regression) | **OLS demand model** per 20-day window + grid search with the capacity rule | simulator | a demand model beats fixed rules; straight lines predict negative sales |
| [v3](algorithms/v3_fluid_model) | **Poisson demand model** (270k observations) + capacity rule | platform | one pooled model cannot fit every market (best price $4–$43) |
| [v4](algorithms/v4_online_learning) | **Online learning**: MAP Poisson regression by Newton's method, per competition | platform | it learned the market, then lost a price war against a following rival |
| [v5](algorithms/v5_reaction_aware) | v4 + **rival reaction model** (least squares): pick the best price *level* against followers | platform (5 runs, 111 competitions) | modelling the opponent matters as much as modelling the customers |
| [v6](algorithms/v6_dynamic_programming) | **Stochastic dynamic programming**: Bellman equation over (day, free seats), seasonal rival forecast | simulator | best overall in both simulators |
| [v7](algorithms/v7_lp_learning) | **Learning approach with LP**: time-varying LAD regression as a linear program, rival best response, Lagrangian price plan | simulator | close to v6 in sim3; prefers price to volume and sells fewer seats |
| [v8](algorithms/v8_q_learning) | **Tabular Q-learning**, no demand model | simulator | model-free learning needs far more than 100 seasons |

Each folder has a `README.md` with the reasoning, the results and the known weaknesses.

## Results on the competition platform

![Platform results](docs/figures/platform_results.png)

| Version | Nightly runs | Competitions | Revenue / season (range of nightly averages) | Seats sold / season |
|---|---|---|---|---|
| v1 template | 3 | 16 | $212 – $1,891 | 26 – 80 |
| v2 booking curve | 2 | 12 | $2,320 – $2,955 | 66 – 72 |
| v3 Poisson model | 1 | 6 | $2,504 | 68 |
| v4 online learning | 1 | 4 | $1,380 | 49 |
| v5 reaction-aware | 5 | 111 | $700 – $2,510 | 27 – 77 |

Every night brings new markets and new rivals, so nights cannot be compared directly.
Per-competition numbers are in [`data/platform_competitions.csv`](data/platform_competitions.csv).

## Simulator benchmark

The platform runs only once a night, so every idea was first tested offline. The simulators call
each algorithm's `p(...)` exactly as the platform does, with the same markets, rivals and random
seeds for every version ([details](simulator/README.md)).

![Simulator benchmark](docs/figures/simulator_benchmark.png)

| Revenue per season | v1 | v2 | v2b | v3 | v4 | v5 | **v6** | v7 | v8 |
|---|---|---|---|---|---|---|---|---|---|
| **sim2**: own demand per market, rival ignores me (24 markets × 40 seasons) | 1,968 | 2,255 | 2,287 | 2,584 | 2,735 | 2,756 | **2,780** | 2,602 | 2,048 |
| **sim3**: 5 kinds of rival, some react to me (25 markets × 60 seasons) | 1,853 | 1,899 | 2,262 | 2,183 | 2,580 | 2,472 | **2,647** | 2,635 | 2,209 |

![sim3 by kind of rival](docs/figures/simulator_by_rival.png)

What the breakdown shows:

- **v5's rival model works against reacting rivals.** It beats v4 by 26% against undercutters
  and by 12% against followers. Against rivals that ignore me it loses 24%, because it
  mistakes them for followers.
- **v6 (dynamic programming) is the best all-rounder.**
  - Against rivals that ignore me it earns 27% more than v5.
  - Against fixed prices it is about equal to v5.
  - Against undercutters it earns about 10% less, and against followers 2% less.
- **v7 (LP learning) is nearly as good overall.** It prefers high prices and sells about 54 seats
  per season, against v6's 62.
- **v8 (Q-learning) beats the rule-based v2 in sim3 but not in sim2, and stays below the model-based versions.**

The simulated demand has the same Poisson structure that v3–v6 assume, so these numbers favour
the model-based versions. They are a fair comparison of ideas on equal terms, but they do not
forecast platform revenue.

## Course methods as runnable demos

Each method of the course is a short, runnable script in [`methods/`](methods/README.md).
The scripts run on real competition data, and [`docs/course_map.md`](docs/course_map.md) maps
every lecture topic to its code.

| | |
|---|---|
| ![Booking curve](docs/figures/m01_booking_curve.png) | ![Dynamic programming](docs/figures/m05_dynamic_programming.png) |
| booking curve vs target curve (`m01`) | value function and bid prices (`m05`) |
| ![LAD vs OLS](docs/figures/m03_lad_vs_ols.png) | ![v4 price war](docs/figures/v4_price_war.png) |
| LAD regression as a linear program (`m03`) | the price war that led to v5 |

## Repository layout

```
algorithms/   v1 ... v8, each: duopoly.py (platform-ready, single file) + README.md
methods/      m01 ... m08: one runnable demo per course method
simulator/    sim1-3 local simulators + benchmark.py
analysis/     platform result summary + chart generation
data/         sample competitions, per-competition platform results, anonymised rival price paths
results/      simulator benchmark output (one row per algorithm, market and season)
docs/         course map and figures
tests/        interface, robustness and speed tests for every algorithm (run in CI)
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                                   # every algorithm: valid prices, edge cases, speed
cd methods && python m05_dynamic_programming.py   # any method demo
cd .. && python simulator/benchmark.py --sim sim3 v6_dynamic_programming v7_lp_learning
```

To use an algorithm on the platform, upload `algorithms/<version>/duopoly.py`. It only needs
NumPy (v1 also uses pandas; v7 uses SciPy).

## Honest limitations

- Revenue on the platform depends on the night's markets and rivals; one run is a noisy measurement.
- My simulators are built on my own demand model, which favours the model-based versions.
- v6–v8 were built after the competition period, so they have no platform results.

## References

- R. Phillips, *Pricing and Revenue Optimization*, Stanford University Press — ch. 3, price response and optimisation.
- D. Bertsimas, G. Perakis, *Dynamic Pricing: A Learning Approach*, MIT, 2001.
- Course materials of *Learning Optimization*, BHT Berlin (not included in this repository).
