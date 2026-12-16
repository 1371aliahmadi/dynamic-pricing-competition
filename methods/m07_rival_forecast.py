"""Method 7 - Forecasting the rival's price (time-series unit).

The course used ARIMA on a competitor price series. In the DPC the rival's price has a strong
within-season pattern and may react to my price, so I compare three simple forecasts of
tomorrow's rival price, fitted on seasons 1-70 and tested on seasons 71-100:
  1. naive          : tomorrow = today
  2. AR(1)          : r_t = a + g r_{t-1}                         (least squares)
  3. reaction model : r_t = a + w my_{t-1} + g r_{t-1}            (least squares, used in v5/v6)
  4. seasonal naive : r_t = mean rival price on day t over the last 5 seasons (used in v6/v7)
"""
import numpy as np
from common import load, plot_style, save


def evaluate(market):
    df = load(market).sort_values(["season", "day"]).copy()
    g = df.groupby("season")
    df["r_prev"] = g.price_competitor.shift(1)
    df["my_prev"] = g.price.shift(1)
    prof = df.pivot(index="season", columns="day", values="price_competitor")
    df["seasonal"] = [prof.loc[max(1, s - 5):s - 1, d].mean() if s > 1 else np.nan for s, d in zip(df.season, df.day)]
    d = df.dropna()
    tr, te = d[d.season <= 70], d[d.season > 70]
    out = {"naive": np.abs(te.price_competitor - te.r_prev).mean()}
    for name, cols in (("AR(1)", ["r_prev"]), ("reaction", ["my_prev", "r_prev"])):
        X = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols])
        b = np.linalg.lstsq(X, tr.price_competitor, rcond=None)[0]
        Xt = np.column_stack([np.ones(len(te))] + [te[c] for c in cols])
        out[name] = np.abs(te.price_competitor - Xt @ b).mean()
        if name == "reaction":
            out["coef"] = b
    out["seasonal naive"] = np.abs(te.price_competitor - te.seasonal).mean()
    return out, df


plt = plot_style()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, market in zip(axes, ["A_independent_rival", "B_following_rival"]):
    res, df = evaluate(market)
    a, w, g = res.pop("coef")
    print(f"{market}: reaction fit r_t = {a:.2f} + {w:.2f} my_(t-1) + {g:.2f} r_(t-1)")
    for k, v in res.items():
        print(f"   mean abs error {k:15s} ${v:6.2f}")
    s = df[df.season == 90]
    ax.plot(s.day, s.price_competitor, label="rival")
    ax.plot(s.day, s.price, label="me", alpha=0.8)
    ax.set(title=f"{market.replace('_', ' ')} (season 90)", xlabel="day", ylabel="price ($)")
    ax.legend(frameon=False)
save(fig, "m07_rival_prices.png")
