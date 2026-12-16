"""Method 4 - Revenue-maximising price: analytic, grid search and gradient descent.

Linear demand from the course:  d(p) = b0 + b1 p + b2 p_rival,  (b1, b2, b0) = (-0.0564, 0.0133, 3.676)
Revenue R(p) = p d(p) is a concave quadratic, so
    dR/dp = b0 + 2 b1 p + b2 p_rival = 0   ->   p* = -(b0 + b2 p_rival) / (2 b1)

Then the capacity lesson from the dynamic-programming lecture: with 20 seats and 10 days, the
"myopic" price p* in every period earns less than a flat, higher price.
"""
import numpy as np
from common import plot_style, save

B1, B2, B0 = -0.0564, 0.0133, 3.676
PC = 50.0
demand = lambda p: B0 + B1 * p + B2 * PC
revenue = lambda p: p * demand(p)

p_analytic = -(B0 + B2 * PC) / (2 * B1)
grid = np.arange(1, 100, 0.5)
p_grid = grid[np.argmax(revenue(grid))]

p, lr, path = 10.0, 5.0, []                      # gradient ascent on R(p)
for it in range(200):
    grad = B0 + 2 * B1 * p + B2 * PC
    p += lr * grad
    path.append(p)
    if abs(grad) < 1e-6:
        break
print(f"optimal price: analytic {p_analytic:.2f} | grid search {p_grid:.2f} | gradient ascent {p:.2f} ({it+1} steps)")


def season(price_fn, cap=20, T=10):
    rev = 0.0
    for t in range(T):
        if cap <= 0:
            break
        pr = price_fn(t)
        d = min(cap, demand(pr))
        rev += pr * d; cap -= d
    return rev, cap


r_myopic, left_m = season(lambda t: p_analytic)
r_flat, left_f = season(lambda t: 42.0)
print(f"20 seats, 10 days: myopic p*={p_analytic:.1f} -> revenue {r_myopic:.0f} ({left_m:.1f} seats left) | "
      f"flat 42 -> revenue {r_flat:.0f} ({left_f:.1f} left)")

# with capacity: the best flat price sells exactly the seats (or is p* if capacity does not bind)
p_cap = (20 / 10 - B0 - B2 * PC) / B1
print(f"price that sells exactly 20 seats in 10 days: {p_cap:.2f} -> revenue {season(lambda t: p_cap)[0]:.0f}")

plt = plot_style()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, revenue(grid), lw=2, label="revenue per period R(p)")
ax.axvline(p_analytic, ls="--", color="grey", label=f"p* = {p_analytic:.1f} (dR/dp = 0)")
ax.plot(path[:15], revenue(np.array(path[:15])), "o", ms=4, label="gradient ascent steps")
ax.set(xlabel="price ($)", ylabel="revenue", title="Revenue curve of a linear demand model")
ax.legend(frameon=False)
save(fig, "m04_price_optimisation.png")
