"""Seeded random bond-universe generator (benchmarks, demos, stress tests). No lookup tables."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import List

import numpy as np

from .conventions import BusinessDayConvention, DayCount
from .instruments.bond import Bond

_DC = list(DayCount)
_BDC = list(BusinessDayConvention)


def generate_universe(n: int, settle: date, seed: int = 7) -> List[Bond]:
    rng = np.random.default_rng(seed)
    bonds = []
    for i in range(n):
        tenor_days = int(rng.integers(200, 365 * 20))
        age_days = int(rng.integers(0, 365 * 5))
        issue = settle - timedelta(days=age_days)
        mat = settle + timedelta(days=tenor_days)
        zero = rng.random() < 0.05
        bonds.append(Bond(
            isin=f"SYN{i:07d}",
            coupon_rate=Decimal(0) if zero else Decimal(int(rng.integers(100, 1300))) / Decimal(10000),
            freq=int(rng.choice([1, 2, 4, 12])),
            issue_date=issue,
            maturity_date=mat,
            day_count=_DC[int(rng.integers(len(_DC)))],
            bdc=_BDC[int(rng.integers(len(_BDC)))],
            calendar="WEEKENDS",
            eom=bool(rng.random() < 0.3),
        ))
    return bonds
