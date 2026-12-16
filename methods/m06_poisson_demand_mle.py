"""Method 6 - Poisson demand model, maximum likelihood by Newton's method.

Daily sales are small counts, so instead of a straight line I model the expected sales as
    lambda = exp(a + b*price + c*rival_price + d*[I am cheaper])
and maximise the Poisson log-likelihood  sum( y*log(lambda) - lambda ).
Newton step: theta <- theta + (X' W X)^-1 X' (y - lambda),  W = diag(lambda).
This is the demand model of algorithms v3-v6 (they add time effects and a prior).
"""
import numpy as np
from common import load, plot_style, save

df = load("A_independent_rival")
df = df[df.competitor_has_capacity & (df.season > 20)]
cheaper = (df.price < df.price_competitor - 0.01).astype(float)
X = np.column_stack([np.ones(len(df)), df.price, df.price_competitor, cheaper])
y = df.demand.values.astype(float)

theta = np.array([np.log(y.mean() + 1e-9), 0, 0, 0])
for it in range(25):
    lam = np.exp(X @ theta)
    grad = X.T @ (y - lam)
    H = (X * lam[:, None]).T @ X
    step = np.linalg.solve(H, grad)
    theta += step
    if np.abs(step).max() < 1e-8:
        break
se = np.sqrt(np.diag(np.linalg.inv(H)))
print(f"Newton converged in {it+1} iterations")
for name, v, s in zip(["a (intercept)", "b (own price)", "c (rival price)", "d (cheaper)"], theta, se):
    print(f"  {name:16s} {v:8.4f}  (s.e. {s:.4f})")
b = theta[1]
print(f"revenue-maximising price ignoring capacity and the rival: 1/|b| = ${-1/b:.1f}")
print(f"being cheaper multiplies expected sales by {np.exp(theta[3]):.2f}")

lam = np.exp(X @ theta)
bins = np.quantile(df.price, np.linspace(0, 1, 11))
idx = np.clip(np.digitize(df.price, bins) - 1, 0, 9)
real = np.array([y[idx == i].mean() for i in range(10)])
pred = np.array([lam[idx == i].mean() for i in range(10)])
mid = np.array([df.price.values[idx == i].mean() for i in range(10)])
plt = plot_style()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(mid, real, "o-", label="real mean sales/day")
ax.plot(mid, pred, "s--", label="Poisson model")
ax.set(xlabel="my price ($, deciles)", ylabel="sales per day", title="Poisson demand model vs data")
ax.legend(frameon=False)
save(fig, "m06_poisson_fit.png")
