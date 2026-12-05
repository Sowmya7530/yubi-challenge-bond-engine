"""Zero curve (log-linear in discount factors) + z-spread."""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence, Tuple

from .context import PricingContext
from .numerics import brent


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously-compounded zero rates at ``tenors`` (years, ACT/365).

    ln DF(t) is linearly interpolated (=> piecewise-constant forward rates, positive-forward
    safe); beyond the last knot the final forward rate is held flat."""
    tenors: Tuple[float, ...]
    zero_rates: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.zero_rates) or not self.tenors:
            raise ValueError("tenors and zero_rates must be equal-length and non-empty")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])) or self.tenors[0] <= 0:
            raise ValueError("tenors must be strictly increasing and positive")

    @classmethod
    def from_pct(cls, tenors: Sequence[float], rates_pct: Sequence[float]) -> "ZeroCurve":
        return cls(tuple(tenors), tuple(r / 100.0 for r in rates_pct))

    def ln_df(self, t: float) -> float:
        if t <= 0:
            return 0.0
        ts = (0.0,) + self.tenors
        ls = (0.0,) + tuple(-z * s for z, s in zip(self.zero_rates, self.tenors))
        i = min(bisect_right(ts, t), len(ts) - 1)
        i0, i1 = (i - 1, i) if i < len(ts) else (len(ts) - 2, len(ts) - 1)
        if t >= ts[-1]:
            i0, i1 = len(ts) - 2, len(ts) - 1
        slope = (ls[i1] - ls[i0]) / (ts[i1] - ts[i0])
        return ls[i0] + slope * (t - ts[i0])

    def df(self, t: float, spread: float = 0.0) -> float:
        return math.exp(self.ln_df(t) - spread * max(t, 0.0))


def price_from_curve(ctx: PricingContext, curve: ZeroCurve, spread: float = 0.0) -> float:
    """Dirty price per 100 discounting each cash flow at its *adjusted pay date*."""
    return math.fsum(
        cf * curve.df((pd - ctx.settle).days / 365.0, spread)
        for cf, pd in zip(ctx.cashflows, ctx.pay_dates)
    )


def z_spread(ctx: PricingContext, curve: ZeroCurve, dirty: float) -> float:
    """Constant continuously-compounded spread over the curve that reprices ``dirty``."""
    return brent(lambda s: price_from_curve(ctx, curve, s) - dirty, -0.5, 5.0)
