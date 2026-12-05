"""Day-count conventions.

All fractions are computed as exact rationals (``fractions.Fraction``) so that coupon
amounts can be derived in ``Decimal`` without binary-float drift.  ``year_fraction`` is
the float view of the same value.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction
from typing import Optional


class DayCount(str, Enum):
    THIRTY_360 = "30/360"            # US / bond basis
    THIRTY_E_360 = "30E/360"         # Eurobond basis
    ACT_365F = "ACT/365F"            # Actual/365 Fixed (common in Indian corporate bonds)
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"    # needs the reference (notional) coupon period


def _is_leap(y: int) -> bool:
    return (y % 4 == 0 and y % 100 != 0) or y % 400 == 0


def _ydays(y: int) -> int:
    return 366 if _is_leap(y) else 365


def _days_30_360(d1: date, d2: date, european: bool) -> int:
    a, b = d1.day, d2.day
    if european:
        a, b = min(a, 30), min(b, 30)
    else:  # US bond basis
        if a == 31:
            a = 30
        if b == 31 and a == 30:
            b = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (b - a)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1 == d2:
        return Fraction(0)
    y1, y2 = d1.year, d2.year
    if y1 == y2:
        return Fraction((d2 - d1).days, _ydays(y1))
    first = Fraction((date(y1 + 1, 1, 1) - d1).days, _ydays(y1))
    last = Fraction((d2 - date(y2, 1, 1)).days, _ydays(y2))
    return first + (y2 - y1 - 1) + last


def year_fraction_exact(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    freq: Optional[int] = None,
) -> Fraction:
    """Exact year fraction from ``d1`` to ``d2`` (d2 >= d1)."""
    if d2 < d1:
        raise ValueError(f"d2 ({d2}) must not precede d1 ({d1})")
    if dc is DayCount.THIRTY_360:
        return Fraction(_days_30_360(d1, d2, False), 360)
    if dc is DayCount.THIRTY_E_360:
        return Fraction(_days_30_360(d1, d2, True), 360)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and freq")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("empty reference period")
        return Fraction((d2 - d1).days, ref_days * freq)
    raise ValueError(f"unsupported day count {dc}")


def year_fraction(dc: DayCount, d1: date, d2: date, **kw) -> float:
    return float(year_fraction_exact(dc, d1, d2, **kw))
