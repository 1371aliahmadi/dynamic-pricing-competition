"""Method 8 - Tabular Q-learning on a simulated selling season.

Environment: 80 seats, 100 days, Poisson demand lambda = exp(0.4 - 0.05 p) (best price ~$20,
capacity does not bind there). State = (20-day block, pace vs linear target); actions = 6 prices.
    Q(s,a) <- Q(s,a) + alpha (r + max_a' Q(s',a') - Q(s,a))
Shows how many seasons model-free learning needs compared with the 100 seasons of one DPC
competition. Algorithm v8 uses the same update inside the real game.
"""
import numpy as np
from common import plot_style, save

rng = np.random.default_rng(0)
PRICES = np.array([10, 15, 20, 25, 35, 50.0])
lam = lambda p: np.exp(0.4 - 0.05 * p)


def state(t, sold):
    gap = sold - 0.8 * t
    return min(t // 20, 4) * 3 + (0 if gap < -4 else 2 if gap > 4 else 1)


def run(n_seasons, alpha=0.1):
    Q = np.zeros((15, len(PRICES)))
    revs = []
    for s in range(n_seasons):
        eps = max(0.02, 0.3 * (1 - s / (0.6 * n_seasons)))
        sold, rev = 0, 0.0
        for t in range(100):
            st = state(t, sold)
            a = rng.integers(len(PRICES)) if rng.random() < eps else int(np.argmax(Q[st]))
            k = min(80 - sold, rng.poisson(lam(PRICES[a])))
            r = PRICES[a] * k
            sold += k; rev += r
            done = t == 99 or sold >= 80
            target = r + (0 if done else Q[state(t + 1, sold)].max())
            Q[st, a] += alpha * (target - Q[st, a])
            if done:
                break
        revs.append(rev)
    return np.array(revs)


best_fixed = max(np.mean([sum(p * min(rng.poisson(lam(p)), 80) for _ in range(100)) for _ in range(50)])
                 for p in PRICES)
plt = plot_style()
fig, ax = plt.subplots(figsize=(6.5, 4))
for n in (100, 2000):
    r = run(n)
    print(f"{n:5d} seasons: mean revenue of the last 20% = {r[-n//5:].mean():7.0f}")
    ax.plot(np.convolve(r, np.ones(20) / 20, mode="valid"), label=f"Q-learning, {n} seasons", alpha=0.8)
print(f"best fixed price (known model): ~{best_fixed:.0f} per season")
ax.axhline(best_fixed, color="grey", ls="--", label="best fixed price")
ax.set(xlabel="season", ylabel="revenue (20-season moving avg)", title="Q-learning needs many seasons", xscale="log")
ax.legend(frameon=False)
save(fig, "m08_q_learning.png")
