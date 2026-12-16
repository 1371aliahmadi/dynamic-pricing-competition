# v8 — Tabular Q-learning (new, after the course)

**Course topics:** reinforcement learning, Q-learning, the Bellman update, ε-greedy exploration.

**How it works** — one season is one episode.
- **State:** 20-day block × pace against a linear booking target (behind / on / ahead) ×
  rival has seats → 30 states.
- **Actions:** my price as a multiple of an anchor (the rival's last price, or my own if he is
  sold out): ×0.70, 0.85, 0.95, 1.00, 1.10, 1.25, 1.50, 2.00.
- **Reward:** revenue of the day; γ = 1 (the season is finite).
- **Update:** `Q(s,a) ← Q(s,a) + α (r + max_a' Q(s',a') − Q(s,a))`, α = 0.1;
  ε falls from 0.30 to 0.02 over 60 seasons.

**Status:** tested in my simulators only. It needs no demand model and beats the hand-made
rules of v2 in sim3 (not in sim2), but it stays clearly below the model-based versions: 100 seasons (10,000 steps) is
little data for 240 Q-values, and its prices are tied to the rival's price. The demo
`methods/m08_q_learning.py` shows how many seasons it needs on a known market.
