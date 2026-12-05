"""Cash-flow schedule generation.

Dates are generated *backwards from maturity* using the roll day anchored on the maturity
date (never iteratively, so there is no day-of-month drift: 31-Aug -> 28-Feb -> 31-Aug).
If the issue date is off-grid the first period is a short stub; ICMA accrual in a stub
uses the notional regular period as the reference.  Long first coupons are not supported.
"""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import List, Optional, Tuple

from ..conventions import Calendar, DayCount, get_calendar, year_fraction_exact
from ..instruments.bond import Bond

PAISE = Decimal("0.01")


@dataclass(frozen=True)
class Period:
    start: date          # accrual start (unadjusted)
    end: date            # accrual end (unadjusted)
    ref_start: date      # notional regular period (for ACT/ACT ICMA)
    ref_end: date
    pay_date: date       # business-day adjusted payment date
    coupon: Decimal      # currency amount, rounded to paise
    is_last: bool


def add_months(anchor: date, months: int, eom: bool = False) -> date:
    total = anchor.year * 12 + (anchor.month - 1) + months
    y, m0 = divmod(total, 12)
    m = m0 + 1
    last = monthrange(y, m)[1]
    anchor_is_eom = anchor.day == monthrange(anchor.year, anchor.month)[1]
    day = last if (eom and anchor_is_eom) else min(anchor.day, last)
    return date(y, m, day)


def quantize(x: Decimal) -> Decimal:
    return x.quantize(PAISE, rounding=ROUND_HALF_UP)


def _dec(fr) -> Decimal:
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def build_schedule(
    bond: Bond,
    calendar: Optional[Calendar] = None,
    trim_after: Optional[date] = None,
) -> List[Period]:
    """Coupon periods issue -> maturity.

    ``trim_after``: stop generating once a grid date <= trim_after has been emitted (that
    period contains ``trim_after``); earlier periods are irrelevant for pricing at that date.
    """
    cal = calendar or get_calendar(bond.calendar)
    step = 12 // bond.freq
    mat = bond.maturity_date

    def grid(k: int) -> date:
        return mat if k == 0 else add_months(mat, -k * step, bond.eom)

    nodes: List[Tuple[date, Optional[int]]] = [(mat, 0)]
    k = 1
    while True:
        d = grid(k)
        if d <= bond.issue_date:
            nodes.append((bond.issue_date, None))
            break
        nodes.append((d, k))
        if trim_after is not None and d <= trim_after:
            break
        k += 1
    nodes.reverse()

    periods: List[Period] = []
    for i in range(len(nodes) - 1):
        start, _ = nodes[i]
        end, k_end = nodes[i + 1]
        assert k_end is not None
        ref_start, ref_end = grid(k_end + 1), grid(k_end)
        frac = year_fraction_exact(
            bond.day_count, start, end, ref_start=ref_start, ref_end=ref_end, freq=bond.freq
        )
        coupon = quantize(bond.face * bond.coupon_rate * _dec(frac))
        periods.append(
            Period(start, end, ref_start, ref_end, cal.adjust(end, bond.bdc), coupon, k_end == 0)
        )
    return periods
