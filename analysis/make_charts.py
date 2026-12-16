"""Charts for the README: platform results per run and the simulator benchmark."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True, "font.size": 10,
                     "text.parse_math": False})
COL = {"v1": "#9aa5b1", "v2": "#e4572e", "v2b": "#f3a712", "v3": "#29a19c", "v4": "#f0c808",
       "v5": "#6c4ab6", "v6": "#1f6feb", "v7": "#2da44e", "v8": "#8c564b"}

# 1. platform results per nightly run
c = pd.read_csv(ROOT / "data" / "platform_competitions.csv")
g = c.groupby(["run_date", "version"]).agg(rev=("revenue_per_season", "mean"), n=("competition_id", "size"),
                                           seats=("seats_per_season", "mean")).reset_index()
fig, ax = plt.subplots(figsize=(10, 4))
x = range(len(g))
ax.bar(x, g.rev, color=[COL[v] for v in g.version], width=0.7)
for i, r in g.iterrows():
    ax.text(i, r.rev + 60, f"${r.rev:,.0f}\n{r.n} comp.", ha="center", fontsize=8)
ax.set_xticks(list(x), [f"{d[5:]}\n{v}" for d, v in zip(g.run_date, g.version)])
ax.set_ylabel("revenue per season ($)")
ax.set_ylim(0, g.rev.max() * 1.25)
ax.set_title("Tested on the competition platform: average revenue per season in each nightly run")
fig.text(0.01, -0.06, "Markets and rivals are new every night, so nights are not directly comparable "
         "(31 Oct had low demand for every team).", fontsize=8, color="grey")
fig.savefig(FIG / "platform_results.png", bbox_inches="tight")

# 2. simulator benchmark
names = {"v1_copycat_template": "v1", "v2_booking_curve": "v2", "v2b_ols_regression": "v2b", "v3_fluid_model": "v3",
         "v4_online_learning": "v4", "v5_reaction_aware": "v5", "v6_dynamic_programming": "v6",
         "v7_lp_learning": "v7", "v8_q_learning": "v8"}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, sim, title in zip(axes, ["sim2", "sim3"], ["sim2: own demand per market, rival does not react",
                                                    "sim3: rivals that react (5 kinds)"]):
    f = ROOT / "results" / f"simulator_{sim}.csv"
    if not f.exists():
        continue
    r = pd.read_csv(f).groupby("algorithm").rev.mean().rename(index=names)
    r = r.reindex([v for v in names.values() if v in r.index])
    ax.bar(r.index, r.values, color=[COL[v] for v in r.index])
    for i, v in enumerate(r.values):
        ax.text(i, v + 40, f"{v:,.0f}", ha="center", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("revenue per season ($)")
    ax.set_ylim(0, r.max() * 1.15)
fig.suptitle("Local simulator: same markets and rivals for every version", y=1.02)
fig.savefig(FIG / "simulator_benchmark.png", bbox_inches="tight")

# 3. sim3 by rival kind
f = ROOT / "results" / "simulator_sim3.csv"
if f.exists():
    t = pd.read_csv(f).pivot_table(index="kind", columns="algorithm", values="rev").rename(columns=names)
    keep = [v for v in ["v2", "v4", "v5", "v6", "v7", "v8"] if v in t.columns]
    t = t[keep]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(keep)
    order = ["replay", "fixed", "follower", "undercutter", "kickass"]
    labels = ["recorded path\n(ignores me)", "fixed price", "follower", "undercutter", "follower, turns\naggressive at s51"]
    for j, v in enumerate(keep):
        ax.bar([i + j * w for i in range(5)], t.loc[order, v], width=w, color=COL[v], label=v)
    ax.set_xticks([i + w * (len(keep) - 1) / 2 for i in range(5)], labels)
    ax.set_ylabel("revenue per season ($)")
    ax.legend(frameon=False, ncol=len(keep))
    ax.set_title("sim3 by kind of rival")
    fig.savefig(FIG / "simulator_by_rival.png", bbox_inches="tight")
print("charts written to", FIG.relative_to(ROOT))
