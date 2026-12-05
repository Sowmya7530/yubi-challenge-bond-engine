"""Benchmark harness (shared by `make bench`, `make run` and bench/benchmark.py)."""
from __future__ import annotations

import platform
import time
from datetime import date

import numpy as np

from .batch import build_table
from .conventions import get_calendar
from .pricing import prepare, price_from_yield, solve_yield
from .pricing.yieldcalc import _dirty
from .universe import generate_universe


def _pct(xs, q):
    return float(np.percentile(xs, q))


def run_benchmark(n: int, scalar_n: int, reps: int, seed: int, settle: date = date(2026, 12, 7)) -> None:
    rng = np.random.default_rng(seed)
    print(f"env: python {platform.python_version()}, numpy {np.__version__}, {platform.machine()}, "
          f"cpu='{platform.processor() or platform.machine()}', seed={seed}")
    bonds = generate_universe(n, settle, seed)

    t = time.perf_counter()
    table, rejects = build_table(bonds, settle, on_error="skip")
    t_build = time.perf_counter() - t
    print(f"universe: {table.n:,} bonds / {table.cf.size:,} cash flows "
          f"(avg {table.cf.size / table.n:.1f}/bond), rejected={len(rejects)}")
    print(f"schedule build (one-off, pure Python): {t_build:.2f}s = {t_build / table.n * 1e6:.0f} us/bond")

    y = rng.uniform(0.02, 0.14, size=table.n)

    lat = []
    for _ in range(reps):
        t = time.perf_counter()
        table.dirty_from_yield(y)
        lat.append(time.perf_counter() - t)
    lat = np.array(lat)
    print(f"batch yield->price, {table.n:,} bonds/call over {reps} calls: "
          f"p50={_pct(lat,50)*1e3:.2f}ms p95={_pct(lat,95)*1e3:.2f}ms p99={_pct(lat,99)*1e3:.2f}ms "
          f"=> {table.n / np.median(lat):,.0f} bonds/s")

    prices = table.dirty_from_yield(y)
    t = time.perf_counter()
    y_back, ok = table.yield_from_dirty(prices)
    t_solve = time.perf_counter() - t
    print(f"batch price->yield ({table.n:,} bonds): {t_solve*1e3:.1f}ms => {table.n / t_solve:,.0f} bonds/s; "
          f"solved={ok.mean()*100:.2f}%  max|y_back-y|={np.nanmax(np.abs(y_back - y)):.2e}")

    # scalar reference on a subset: speed + parity
    sub = bonds[:scalar_n]
    ctxs = []
    for b in sub:
        try:
            ctxs.append(prepare(b, settle, get_calendar(b.calendar)))
        except ValueError:
            pass
    ys = y[: len(ctxs)]
    per_call = []
    t = time.perf_counter()
    scalar_prices = []
    for c, yy in zip(ctxs, ys):
        t0 = time.perf_counter()
        scalar_prices.append(_dirty(c, float(yy)))
        per_call.append(time.perf_counter() - t0)
    t_scalar = time.perf_counter() - t
    sub_table, _ = build_table(sub, settle, on_error="skip")
    t = time.perf_counter()
    for _ in range(20):
        bp = sub_table.dirty_from_yield(ys)
    t_batch_sub = (time.perf_counter() - t) / 20
    print(f"scalar reference, per-bond pricing latency: p50={_pct(per_call,50)*1e6:.1f}us "
          f"p95={_pct(per_call,95)*1e6:.1f}us p99={_pct(per_call,99)*1e6:.1f}us")
    print(f"speedup batch vs scalar loop ({len(ctxs):,} bonds): {t_scalar / t_batch_sub:,.0f}x")
    rel = np.max(np.abs(bp - np.array(scalar_prices)) / np.array(scalar_prices))
    print(f"scalar/batch parity: max relative difference = {rel:.2e}")
