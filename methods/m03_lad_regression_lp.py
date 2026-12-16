"""Method 3 - Least absolute deviations (LAD) regression as a linear program.

    min  sum_i e_i   s.t.  -e_i <= y_i - (b0 + b1 x_i) <= e_i

The course solved this with Pyomo + HiGHS; here the same LP goes to HiGHS via
scipy.optimize.linprog. Compared with OLS on prices with outliers: LAD fits the median and is
robust to them. Used (with time-varying betas and smoothness constraints) in algorithm v7.
"""
import numpy as np
from scipy.optimize import linprog
from common import load, plot_style, save


def lad(X, y):
    n, k = X.shape
    c = np.concatenate([np.zeros(k), np.ones(n)])
    A = np.vstack([np.hstack([-X, -np.eye(n)]), np.hstack([X, -np.eye(n)])])
    b = np.concatenate([-y, y])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * k + [(0, None)] * n, method="highs")
    return res.x[:k]


# rival's price today vs my price yesterday (market B: the rival follows me)
df = load("B_following_rival").sort_values(["season", "day"])
df["my_yesterday"] = df.groupby("season").price.shift(1)
d = df.dropna().query("season > 80")
X = np.column_stack([np.ones(len(d)), d.my_yesterday])
y = d.price_competitor.values

b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
b_lad = lad(X, y)
print(f"rival_t = a + w * my_(t-1)   ({len(d)} days, seasons 81-100)")
print(f"  OLS: a = {b_ols[0]:6.2f}, w = {b_ols[1]:.3f}")
print(f"  LAD: a = {b_lad[0]:6.2f}, w = {b_lad[1]:.3f}")
print(f"  mean |residual|  OLS {np.abs(y - X @ b_ols).mean():.2f}   LAD {np.abs(y - X @ b_lad).mean():.2f}")

plt = plot_style()
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(d.my_yesterday, y, s=6, alpha=0.4, label="days")
xs = np.linspace(d.my_yesterday.min(), d.my_yesterday.max(), 50)
ax.plot(xs, b_ols[0] + b_ols[1] * xs, lw=2, label="OLS")
ax.plot(xs, b_lad[0] + b_lad[1] * xs, lw=2, ls="--", label="LAD (linear program)")
ax.set(xlabel="my price yesterday ($)", ylabel="rival price today ($)", title="A following rival: OLS vs LAD")
ax.legend(frameon=False)
save(fig, "m03_lad_vs_ols.png")
