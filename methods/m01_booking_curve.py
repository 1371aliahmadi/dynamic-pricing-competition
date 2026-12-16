"""Method 1 - Booking curve vs target curve (capacity utilisation).

Booking curve: cumulative seats sold by day t in one season.
Target curve : the booking curve I *want* - here the average curve of my best 20% seasons.
The gap (sold - target) says whether I am behind (lower the price) or ahead (raise it).
This is the idea behind algorithm v2.
"""
import numpy as np
from common import load, plot_style, save, CAPACITY

df = load("A_independent_rival")
curves = df.pivot(index="season", columns="day", values="demand").fillna(0).cumsum(axis=1).clip(upper=CAPACITY)
revenue = (df.price * df.demand).groupby(df.season).sum()

top = revenue[revenue >= revenue.quantile(0.8)].index
target = curves.loc[top].mean()
lo, hi = curves.loc[top].quantile(0.1), curves.loc[top].quantile(0.9)

print(f"seasons: {len(curves)}, top-20% seasons: {len(top)} (revenue >= ${revenue.quantile(0.8):,.0f})")
for d in (25, 50, 75, 100):
    print(f"  target at day {d:3d}: {target[d]:5.1f} seats  (10-90% band {lo[d]:.0f}-{hi[d]:.0f})")

worst = revenue.idxmin()
gap = curves.loc[worst] - target
print(f"worst season {worst}: ${revenue[worst]:,.0f}; gap to target at day 50 = {gap[50]:+.1f} seats")

plt = plot_style()
fig, ax = plt.subplots(figsize=(7, 4))
days = target.index
ax.fill_between(days, lo, hi, alpha=0.2, label="10-90% band of best seasons")
ax.plot(days, target, lw=2.5, label="target curve (mean of best 20%)")
ax.plot(days, curves.loc[worst], lw=1.5, ls="--", label=f"booking curve, worst season ({worst})")
ax.plot(days, curves.loc[revenue.idxmax()], lw=1.5, ls=":", label="booking curve, best season")
ax.set(xlabel="selling day", ylabel="seats sold (cumulative)", title="Booking curve vs target curve")
ax.legend(frameon=False)
save(fig, "m01_booking_curve.png")
