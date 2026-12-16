"""Method 5 - Dynamic programming: value function over time and free capacity.

Course notebook "Dynamic Programming 1" (tasks 3-5):
  * demand model d = b0 + b1 p + b2 p_rival, rival at $50, at most 5 seats per period
  * choosing a demand level k in {0..5} = choosing the price that produces it:
        p(k) = (k - b0 - b2 p_rival) / b1
  * Bellman equation (t = periods left, x = free seats):
        V_t(x) = max_{k <= min(5, x)}  p(k) k + V_{t-1}(x - k),     V_0(x) = 0
  * best_action(t, x) = the price of the maximising k (ties -> highest price).

Then the stochastic version used in algorithm v6: Poisson demand and expectation over k.
"""
import numpy as np
from scipy.stats import poisson
from common import plot_style, save

B1, B2, B0, PC = -0.0564, 0.0133, 3.676, 50.0
CAP, T, KMAX = 80, 100, 5
price_for = lambda k: (k - B0 - B2 * PC) / B1

V = np.zeros((T + 1, CAP + 1))
policy = np.zeros((T + 1, CAP + 1))
for t in range(1, T + 1):
    for x in range(CAP + 1):
        best, best_p = -1.0, 0.0
        for k in range(0, min(KMAX, x) + 1):
            val = price_for(k) * k + V[t - 1, x - k]
            if val > best + 1e-9 or (abs(val - best) <= 1e-9 and price_for(k) > best_p):
                best, best_p = val, price_for(k)
        V[t, x], policy[t, x] = best, best_p

print("deterministic DP (course setting): 100 periods, 80 seats")
print(f"  V_100(80) = {V[100, 80]:,.1f}   best first price = {policy[100, 80]:.1f}")
print(f"  best_action(t=10 periods left, x=45 seats) = {policy[10, 45]:.1f}")
print(f"  marginal value of the 80th seat with 100 periods left: {V[100, 80] - V[100, 79]:.1f}")

# 20 seats / 10 periods (lecture example): DP vs myopic p* = 38.5 (770) and flat 42 (828)
V2 = np.zeros((11, 21))
for t in range(1, 11):
    for x in range(21):
        V2[t, x] = max(price_for(k) * k + V2[t - 1, x - k] for k in range(0, min(KMAX, x) + 1))
print(f"  20 seats, 10 periods, integer demand levels: V = {V2[10, 20]:.1f}")

# stochastic DP: demand ~ Poisson(lambda(p)), lambda = max(0.05, linear model)
grid = np.arange(5, 80, 0.5)
lam = np.maximum(0.05, B0 + B1 * grid + B2 * PC)
Vs = np.zeros((T + 1, CAP + 1))
pol_s = np.zeros((T + 1, CAP + 1))
ks = np.arange(0, 30)
pk = poisson.pmf(ks[None, :], lam[:, None])
pk[:, -1] += 1 - pk.sum(axis=1)
for t in range(1, T + 1):
    for x in range(CAP + 1):
        s = np.minimum(ks, x)
        q = (pk * (grid[:, None] * s[None, :] + Vs[t - 1, x - s][None, :])).sum(axis=1)
        i = int(np.argmax(q)); Vs[t, x], pol_s[t, x] = q[i], grid[i]
print(f"stochastic DP (Poisson demand): V_100(80) = {Vs[100, 80]:,.1f}, first price {pol_s[100, 80]:.1f}")

plt = plot_style()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
im = axes[0].imshow(policy[1:, :].T, origin="lower", aspect="auto", cmap="viridis", extent=[1, T, 0, CAP])
axes[0].set(xlabel="periods left", ylabel="free seats", title="Optimal price (deterministic DP)")
fig.colorbar(im, ax=axes[0], label="price ($)")
for t in (10, 50, 100):
    axes[1].plot(np.diff(Vs[t]), label=f"{t} periods left")
axes[1].set(xlabel="free seats x", ylabel="V(x) - V(x-1)", title="Marginal seat value (stochastic DP)")
axes[1].legend(frameon=False)
save(fig, "m05_dynamic_programming.png")
