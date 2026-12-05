"""Pre-computed, settlement-specific cash-flow state for one bond (the scalar reference path).

Pricing convention (street / "SIA" yield formula):  with ``w`` the time remaining until the next coupon
as a fraction of the *notional regular* coupon period, the i-th remaining cash flow is discounted
by ``(1 + y/f) ** (w + i)``.  Accrued interest uses the bond's own day-count.
All prices are per 100 of face value.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional, Tuple

from ..conventions import Calendar, get_calendar, year_fraction_exact
from ..instruments.bond import Bond
from ..schedule import build_schedule
from ..schedule.generator import _dec, quantize


class MaturedBondError(ValueError):
    """Settlement is on/after maturity (or before issue): nothing left to price."""


@dataclass(frozen=True)
class PricingContext:
    isin: str
    freq: int
    settle: date
    coupon_rate: float
    face: float
    cashflows: Tuple[float, ...]   # per 100 face, remaining coupons (+ redemption on last)
    exponents: Tuple[float, ...]   # w + i, in coupon periods
    pay_dates: Tuple[date, ...]
    accrued: float                 # per 100 face
    w: float


def prepare(bond: Bond, settle: date, calendar: Optional[Calendar] = None) -> PricingContext:
    if settle >= bond.maturity_date:
        raise MaturedBondError(f"{bond.isin}: settlement {settle} is on/after maturity {bond.maturity_date}")
    if settle < bond.issue_date:
        raise MaturedBondError(f"{bond.isin}: settlement {settle} precedes issue {bond.issue_date}")

    cal = calendar or get_calendar(bond.calendar)
    periods = [p for p in build_schedule(bond, cal, trim_after=settle) if p.end > settle]
    cur = periods[0]
    assert cur.start <= settle < cur.end

    kw = dict(ref_start=cur.ref_start, ref_end=cur.ref_end, freq=bond.freq)
    elapsed = year_fraction_exact(bond.day_count, cur.start, settle, **kw)
    # w = remaining time to the next coupon measured in *notional regular periods*.  Dividing by the
    # notional period (not the possibly-short stub itself) is what keeps stub pricing correct.
    remaining = year_fraction_exact(bond.day_count, settle, cur.end, **kw)
    notional = year_fraction_exact(bond.day_count, cur.ref_start, cur.ref_end, **kw)
    w = float(remaining / notional)

    accrued_amt = quantize(bond.face * bond.coupon_rate * _dec(elapsed))
    scale = Decimal(100) / bond.face
    cfs, pays = [], []
    for p in periods:
        amt = p.coupon + (bond.face if p.is_last else Decimal(0))
        cfs.append(float(amt * scale))
        pays.append(p.pay_date)
    return PricingContext(
        isin=bond.isin,
        freq=bond.freq,
        settle=settle,
        coupon_rate=float(bond.coupon_rate),
        face=float(bond.face),
        cashflows=tuple(cfs),
        exponents=tuple(w + i for i in range(len(cfs))),
        pay_dates=tuple(pays),
        accrued=float(accrued_amt * scale),
        w=w,
    )
