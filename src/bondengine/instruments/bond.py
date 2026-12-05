"""Term-sheet model for plain fixed-rate bullet bonds (incl. zero-coupon)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

from ..conventions import BusinessDayConvention, DayCount

VALID_FREQ = (1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    isin: str
    coupon_rate: Decimal            # annual, as a fraction (0.0875 == 8.75%)
    freq: int                       # coupons per year (also the yield compounding frequency)
    issue_date: date
    maturity_date: date
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    face: Decimal = Decimal("100")
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS"
    eom: bool = False               # end-of-month roll rule

    def __post_init__(self) -> None:
        if self.freq not in VALID_FREQ:
            raise ValueError(f"{self.isin}: freq must be one of {VALID_FREQ}, got {self.freq}")
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.isin}: maturity must be after issue date")
        if self.coupon_rate < 0:
            raise ValueError(f"{self.isin}: negative coupon not supported")
        if self.face <= 0:
            raise ValueError(f"{self.isin}: face value must be positive")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Bond":
        return cls(
            isin=str(d["isin"]),
            coupon_rate=Decimal(str(d["coupon_pct"])) / Decimal(100),
            freq=int(d["freq"]),
            issue_date=date.fromisoformat(d["issue_date"]),
            maturity_date=date.fromisoformat(d["maturity_date"]),
            day_count=DayCount(d.get("day_count", DayCount.ACT_ACT_ICMA.value)),
            face=Decimal(str(d.get("face", "100"))),
            bdc=BusinessDayConvention(d.get("bdc", "FOLLOWING")),
            calendar=d.get("calendar", "WEEKENDS"),
            eom=bool(d.get("eom", False)),
        )


def load_term_sheets(path: str | Path) -> List[Dict[str, Any]]:
    """Raw term-sheet dicts (kept raw so optional market-quote fields survive)."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("term-sheet file must contain a JSON list")
    return data
