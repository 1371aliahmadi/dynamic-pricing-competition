# Course map: from lecture topic to code

The module *Learning Optimization* (BHT Berlin, MSc Data Science) teaches pricing and
revenue optimisation through the Dynamic Pricing Competition (DPC). This table links each topic
of the course materials to where it is implemented in this repository.

| # | Course topic | What it is | Demo | Algorithm |
|---|---|---|---|---|
| 1 | Pricing and revenue optimisation process; price-response functions (Phillips, ch. 3) | price elasticity, revenue = p·d(p), capacity-constrained optimum | `m04` | v3 |
| 2 | Introduction to dynamic pricing and the DPC | the game, the `p(...)` interface, information dump | — | v1 |
| 3 | Loading platform data, basic statistics, local simulation | reading the nightly results, simulating seasons | — | `simulator/` |
| 4 | Booking curves and capacity utilisation | target curve vs booking curve, pacing | `m01` | v2 |
| 5 | Nonlinear optimisation, gradient descent, pricing strategies | optimality conditions, gradient methods, price-matching spirals | `m04` | v5 |
| 6 | Demand estimation by linear regression (OLS) | demand = b0 + b1·p + b2·p_rival per time window | `m02` | v2b |
| 7 | Optimisation modelling: OLS and LAD regression as optimisation problems, linear programming (Pyomo/HiGHS) | LAD as an LP | `m03` | v7 |
| 8 | A learning approach to dynamic pricing with nonlinear and linear optimisation (Bertsimas & Perakis) | time-varying betas by LP, rival best response, joint price plan | — | v7 |
| 9 | Time-series forecasting of competitor prices (ARIMA) | forecasting the rival's next price | `m07` | v5–v7 |
| 10 | Dynamic programming | Bellman equation, value function V_t(x), best action | `m05` | v6 |
| 11 | Reinforcement learning for dynamic pricing | Q-learning | `m08` | v8 |
| — | Beyond the lectures | Poisson regression with Newton's method, MAP priors, online learning, rival reaction model | `m06` | v3–v6 |

The original course slides and notebooks belong to the lecturers and are not included.
