"""Command-line interface:  python -m bondengine {demo,price,cashflows,bench}"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from .batch import build_table
from .conventions import Calendar, register_calendar
from .elasticity import fit_demand, make_quote, simulate_rfq
from .instruments import Bond, load_term_sheets
from .pricing import ZeroCurve, prepare, price_from_curve, price_from_yield, risk, solve_yield, z_spread
from .conventions import get_calendar

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample"


def _load_calendars(paths):
    for p in paths or []:
        register_calendar(Calendar.from_json(p))


def cmd_price(args) -> int:
    _load_calendars(args.calendar_file)
    sheets = load_term_sheets(args.termsheets)
    settle = date.fromisoformat(args.settle)
    print(f"{'ISIN':<14}{'Yield%':>9}{'Clean':>11}{'Accrued':>10}{'Dirty':>11}{'ModDur':>8}{'Convex':>9}{'DV01':>9}")
    rc = 0
    for raw in sheets:
        try:
            bond = Bond.from_dict(raw)
            ctx = prepare(bond, settle, get_calendar(bond.calendar))
            if "yield_pct" in raw:
                y = float(raw["yield_pct"]) / 100.0
            elif "clean_price" in raw:
                y = solve_yield(ctx, clean=float(raw["clean_price"]))
            else:
                raise ValueError("need yield_pct or clean_price")
            pr, rk = price_from_yield(ctx, y), risk(ctx, y)
            print(f"{bond.isin:<14}{y*100:>9.4f}{pr.clean:>11.4f}{pr.accrued:>10.4f}{pr.dirty:>11.4f}"
                  f"{rk.modified:>8.3f}{rk.convexity:>9.2f}{rk.dv01:>9.5f}")
        except Exception as e:  # one bad bond must not sink the run
            rc = 1
            print(f"{raw.get('isin', '?'):<14}ERROR: {e}")
    return rc


def cmd_cashflows(args) -> int:
    _load_calendars(args.calendar_file)
    raw = next(r for r in load_term_sheets(args.termsheets) if r["isin"] == args.isin)
    bond = Bond.from_dict(raw)
    ctx = prepare(bond, date.fromisoformat(args.settle), get_calendar(bond.calendar))
    print(f"{bond.isin}  accrued={ctx.accrued:.6f}  w={ctx.w:.6f}  (per 100 face)")
    for pd, cf, e in zip(ctx.pay_dates, ctx.cashflows, ctx.exponents):
        print(f"  {pd}  {pd.strftime('%a')}  cf={cf:>10.4f}  exponent={e:.4f}")
    return 0


def cmd_bench(args) -> int:
    from .bench import run_benchmark
    run_benchmark(args.n, args.scalar_n, args.reps, args.seed)
    return 0


def cmd_demo(args) -> int:
    _load_calendars([SAMPLE / "calendar_india_sample.json"])
    settle = date(2026, 12, 7)
    print("=" * 78 + "\n1) Term sheets -> prices & risk (settlement %s)\n" % settle + "=" * 78)
    ns = argparse.Namespace(termsheets=SAMPLE / "term_sheets.json", settle=settle.isoformat(),
                            calendar_file=[SAMPLE / "calendar_india_sample.json"])
    cmd_price(ns)

    print("\n" + "=" * 78 + "\n2) Cash-flow schedule with holiday/weekend adjustment (IN-CORP-2)\n" + "=" * 78)
    cmd_cashflows(argparse.Namespace(termsheets=SAMPLE / "term_sheets.json", isin="IN-CORP-2",
                                     settle=settle.isoformat(), calendar_file=None))

    print("\n" + "=" * 78 + "\n3) Curve pricing & z-spread (IN-CORP-1)\n" + "=" * 78)
    curve_raw = json.loads((SAMPLE / "curve.json").read_text())
    curve = ZeroCurve.from_pct(curve_raw["tenors_years"], curve_raw["zero_rates_pct"])
    raw = next(r for r in load_term_sheets(SAMPLE / "term_sheets.json") if r["isin"] == "IN-CORP-1")
    bond = Bond.from_dict(raw)
    ctx = prepare(bond, settle, get_calendar(bond.calendar))
    y = float(raw["yield_pct"]) / 100
    dirty = price_from_yield(ctx, y).dirty
    print(f"  dirty (street yield {y*100:.2f}%)      : {dirty:.4f}")
    print(f"  dirty (risk-free curve, 0 spread)  : {price_from_curve(ctx, curve):.4f}")
    print(f"  z-spread to reprice street dirty   : {z_spread(ctx, curve, dirty)*1e4:.1f} bp")

    print("\n" + "=" * 78 + "\n4) Demand elasticity -> profit-maximising offer (IN-CORP-1)\n" + "=" * 78)
    fair = price_from_yield(ctx, y).clean
    for label, n in (("ample RFQ history (n=400)", 400), ("sparse RFQ history (n=6)", 6)):
        m, q = simulate_rfq(n, true_beta=2.5, q0=8.0, m_max=1.5, seed=11)
        fit = fit_demand(m, q)
        qt = make_quote(fair, fit, cost=0.05, m_min=0.0, m_max=1.5, fallback=0.30, ctx=ctx)
        est = f"beta={fit.beta:.3f}+/-{fit.se_beta:.3f} (true 2.5)" if fit.ok else f"fit rejected: {fit.reason}"
        print(f"  {label}: {est}")
        print(f"    offer clean {qt.offer_clean:.4f} (markup {qt.markup:.3f}, 95% CI {qt.markup_ci[0]:.3f}..{qt.markup_ci[1]:.3f}), "
              f"offer yield {qt.offer_yield*100:.4f}%, degraded={qt.degraded}")

    print("\n" + "=" * 78 + "\n5) Batch engine smoke benchmark (use `make bench` for the full run)\n" + "=" * 78)
    from .bench import run_benchmark
    run_benchmark(n=20000, scalar_n=2000, reps=30, seed=7, settle=settle)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bondengine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)

    sp = sub.add_parser("price")
    sp.add_argument("--termsheets", required=True)
    sp.add_argument("--settle", required=True, help="YYYY-MM-DD")
    sp.add_argument("--calendar-file", action="append")
    sp.set_defaults(fn=cmd_price)

    sc = sub.add_parser("cashflows")
    sc.add_argument("--termsheets", required=True)
    sc.add_argument("--isin", required=True)
    sc.add_argument("--settle", required=True)
    sc.add_argument("--calendar-file", action="append")
    sc.set_defaults(fn=cmd_cashflows)

    sb = sub.add_parser("bench")
    sb.add_argument("--n", type=int, default=200_000)
    sb.add_argument("--scalar-n", type=int, default=5_000)
    sb.add_argument("--reps", type=int, default=50)
    sb.add_argument("--seed", type=int, default=7)
    sb.set_defaults(fn=cmd_bench)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
