"""Every algorithm must follow the platform interface: p(...) -> (price, information_dump),
return a valid price every day, survive odd inputs and stay fast."""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ALGOS = sorted(p.parent.name for p in (ROOT / "algorithms").glob("*/duopoly.py"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "algorithms" / name / "duopoly.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def play(mod, seasons=3, rival=lambda t: 30.0, rival_cap=lambda t: True, seed=0):
    rng = np.random.default_rng(seed)
    dump, slowest, prices = None, 0.0, []
    for s in range(1, seasons + 1):
        mp, cp, dm = [], [], []
        for t in range(1, 102):
            hp = None if t == 1 else np.array([mp, cp])
            hd = None if t == 1 else np.array(dm)
            t0 = time.perf_counter()
            price, dump = mod.p(s, t, hp, hd, rival_cap(t), dump)
            slowest = max(slowest, time.perf_counter() - t0)
            if t == 101:
                break
            assert price is not None and np.isfinite(price) and price > 0, (s, t, price)
            prices.append(price)
            lam = np.exp(0.3 - 0.04 * price + 0.015 * rival(t))
            dm.append(min(80 - sum(dm), rng.poisson(lam)))
            mp.append(price); cp.append(rival(t))
    return prices, slowest


@pytest.mark.parametrize("name", ALGOS)
def test_valid_prices_and_speed(name):
    prices, slowest = play(load(name))
    assert len(prices) == 300
    assert slowest < 2.0          # the platform allows a few seconds per call


@pytest.mark.parametrize("name", ALGOS)
def test_rival_sold_out(name):
    prices, _ = play(load(name), seasons=2, rival_cap=lambda t: t < 30)
    assert all(np.isfinite(prices))


@pytest.mark.parametrize("name", ALGOS)
def test_extreme_rival_prices(name):
    for r in (0.5, 400.0):
        prices, _ = play(load(name), seasons=1, rival=lambda t, r=r: r)
        assert all(0 < x <= 1000 for x in prices)
