"""Benchmark pricing algorithms in the local simulators.

    python simulator/benchmark.py                      # all algorithms, sim2 + sim3
    python simulator/benchmark.py --sim sim3 v6_dynamic_programming v7_lp_learning

sim2: 24 markets x 40 seasons. Each market has its own random demand model (price sensitivity
      varies 14x); the rival replays recorded price paths and does not react to me.
sim3: 25 markets x 60 seasons, rivals of five kinds - replay, fixed price, follower,
      undercutter and a follower that switches to aggressive low prices in season 51.
Rival price paths come from data/rival_price_paths.npz (real platform runs, anonymised).
Results go to results/simulator_<sim>.csv (one row per algorithm, market and season).
"""
import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import sim2, sim3  # noqa: E402

ALGOS = ["v1_copycat_template", "v2_booking_curve", "v2b_ols_regression", "v3_fluid_model", "v4_online_learning",
         "v5_reaction_aware", "v6_dynamic_programming", "v7_lp_learning", "v8_q_learning"]


def load_paths():
    z = np.load(ROOT / "data" / "rival_price_paths.npz")
    return [("rival", str(m), pr) for m, pr in zip(z["market"], z["prices"])]


def run(job):
    sim, name = job
    path = str(ROOT / "algorithms" / name / "duopoly.py")
    t0 = time.time()
    if sim == "sim3":
        r = sim3.evaluate(path, load_paths(), n_comp=25, n_seasons=60, seed=5)
    else:
        r = sim2.evaluate(path, load_paths(), n_comp=24, n_seasons=40, seed=3)
    r.insert(0, "algorithm", name)
    print(f"{sim} {name:24s} revenue/season {r.rev.mean():7.0f}  seats {r.sold.mean():5.1f}  "
          f"slowest call {r.tmax.max():.3f}s  ({time.time() - t0:.0f}s)", flush=True)
    return sim, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("algorithms", nargs="*", default=ALGOS)
    ap.add_argument("--sim", choices=["sim2", "sim3", "both"], default="both")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    sims = ["sim2", "sim3"] if a.sim == "both" else [a.sim]
    jobs = [(s, n) for s in sims for n in a.algorithms]
    with Pool(a.workers) as pool:
        out = pool.map(run, jobs)
    (ROOT / "results").mkdir(exist_ok=True)
    for s in sims:
        df = pd.concat([r for sim, r in out if sim == s])
        df.to_csv(ROOT / "results" / f"simulator_{s}.csv", index=False)
        by = df.groupby("algorithm").agg(revenue=("rev", "mean"), seats=("sold", "mean"))
        print(f"\n{s}:\n{by.round(1).sort_values('revenue').to_string()}")
        if s == "sim3":
            print(df.pivot_table(index="algorithm", columns="kind", values="rev").round(0).to_string())
