"""Yield <-> price, risk measures. Pure-Python scalar reference implementation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .context import PricingContext
from .numerics import SolverError, brent

Y_LO, Y_HI = -0.5, 20.0   # yield search bracket (annual, as fraction)


@dataclass(frozen=True)
class PriceResult:
    clean: float
    dirty: float
    accrued: float


@dataclass(frozen=True)
class Risk:
    macaulay: float   # years
    modified: float
    convexity: float
    dv01: float       # price change per 1bp, per 100 face


def _dirty(ctx: PricingContext, y: float) -> float:
    base = 1.0 + y / ctx.freq
    return math.fsum(cf * base ** (-e) for cf, e in zip(ctx.cashflows, ctx.exponents))


def _dirty_and_slope(ctx: PricingContext, y: float):
    f = ctx.freq
    base = 1.0 + y / f
    p = d = 0.0
    for cf, e in zip(ctx.cashflows, ctx.exponents):
        pv = cf * base ** (-e)
        p += pv
        d -= e * pv / (f * base)
    return p, d


def price_from_yield(ctx: PricingContext, y: float) -> PriceResult:
    if not (Y_LO <= y <= Y_HI):
        raise ValueError(f"yield {y} outside supported range [{Y_LO}, {Y_HI}]")
    dirty = _dirty(ctx, y)
    return PriceResult(clean=dirty - ctx.accrued, dirty=dirty, accrued=ctx.accrued)


def solve_yield(
    ctx: PricingContext,
    clean: Optional[float] = None,
    dirty: Optional[float] = None,
    tol: float = 1e-12,
) -> float:
    """Safeguarded Newton on a maintained bracket (bisection step whenever Newton leaves the
    bracket); Brent as a last-resort fallback.  Price is strictly decreasing and convex in
    yield, so the bracket always contains exactly one root."""
    if (clean is None) == (dirty is None):
        raise ValueError("give exactly one of clean= or dirty=")
    target = dirty if dirty is not None else clean + ctx.accrued
    if not math.isfinite(target) or target <= 0:
        raise SolverError(f"price must be positive and finite, got {target}")
    lo, hi = Y_LO, Y_HI
    if not (_dirty(ctx, hi) <= target <= _dirty(ctx, lo)):
        raise SolverError(f"{ctx.isin}: price {target:.6f} implies a yield outside [{Y_LO}, {Y_HI}]")
    y = min(max(ctx.coupon_rate, 0.01), 0.5)
    for _ in range(100):
        p, dp = _dirty_and_slope(ctx, y)
        r = p - target
        if r > 0:
            lo = y
        else:
            hi = y
        y_new = y - r / dp if dp != 0 else float("nan")
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) < tol:
            return y_new
        y = y_new
    return brent(lambda v: _dirty(ctx, v) - target, Y_LO, Y_HI)


def risk(ctx: PricingContext, y: float) -> Risk:
    f = ctx.freq
    base = 1.0 + y / f
    pvs = [cf * base ** (-e) for cf, e in zip(ctx.cashflows, ctx.exponents)]
    dirty = math.fsum(pvs)
    mac = math.fsum(e / f * pv for e, pv in zip(ctx.exponents, pvs)) / dirty
    mod = mac / base
    conv = math.fsum(e * (e + 1) * pv for e, pv in zip(ctx.exponents, pvs)) / (f * f * base * base * dirty)
    return Risk(macaulay=mac, modified=mod, convexity=conv, dv01=mod * dirty * 1e-4)
