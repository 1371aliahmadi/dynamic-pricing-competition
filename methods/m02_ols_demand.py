"""Method 2 - Linear demand model by ordinary least squares (OLS).

    demand = b0 + b1 * price + b2 * price_rival + e        one model per 20-day window

Solved with the normal equations  b = (X'X)^-1 X'y. Evaluated out of sample:
fit on seasons 1-70, predict total sales of seasons 71-100.
This is the model behind algorithm v2b.
"""
import numpy as np
from common import load, plot_style, save

df = load("A_independent_rival")
df = df[df.competitor_has_capacity]
df["window"] = (df.day - 1) // 20

train, test = df[df.season <= 70], df[df.season > 70]
betas = {}
print("window   b0       b1 (own)   b2 (rival)   R^2")
for w, g in train.groupby("window"):
    X = np.column_stack([np.ones(len(g)), g.price, g.price_competitor])
    y = g.demand.values
    b = np.linalg.solve(X.T @ X, X.T @ y)                      # normal equations
    r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    betas[w] = b
    print(f"days {20*w+1:3d}-{20*w+20:<3d} {b[0]:7.3f}  {b[1]:9.4f}  {b[2]:10.4f}  {r2:6.3f}")

pred = np.array([max(0.0, betas[w] @ [1, p, pc]) for w, p, pc in zip(test.window, test.price, test.price_competitor)])
real_season = test.demand.groupby(test.season).sum()
pred_season = test.assign(pred=pred).pred.groupby(test.season).sum()
err = (pred_season - real_season) / real_season
print(f"\nout of sample (seasons 71-100): total sales error {pred_season.sum()/real_season.sum()-1:+.1%}, "
      f"median |error| per season {err.abs().median():.1%}")

b1 = betas[2][1]
p_mean = train[train.window == 2].price.mean()
d_mean = train[train.window == 2].demand.mean()
print(f"price elasticity at the mean (days 41-60): {b1 * p_mean / d_mean:.2f}")

plt = plot_style()
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(real_season, pred_season, s=18)
m = max(real_season.max(), pred_season.max()) * 1.05
ax.plot([0, m], [0, m], color="grey", lw=1)
ax.set(xlabel="real seats sold per season", ylabel="predicted by OLS", title="OLS demand model, out-of-sample seasons")
save(fig, "m02_ols_out_of_sample.png")
