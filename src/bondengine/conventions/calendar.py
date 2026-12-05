"""Holiday calendars and business-day adjustment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, FrozenSet


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class Calendar:
    name: str
    holidays: FrozenSet[date] = field(default_factory=frozenset)
    weekend: FrozenSet[int] = frozenset({5, 6})  # Mon=0 ... Sun=6

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(60):  # guard against degenerate calendars
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"calendar {self.name!r} has no business day near {d}")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, +1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            r = self._roll(d, +1)
            return r if r.month == d.month else self._roll(d, -1)
        raise ValueError(f"unsupported convention {bdc}")

    @classmethod
    def from_json(cls, path: str | Path) -> "Calendar":
        raw = json.loads(Path(path).read_text())
        return cls(
            name=raw["name"],
            holidays=frozenset(date.fromisoformat(s) for s in raw["holidays"]),
            weekend=frozenset(raw.get("weekend", [5, 6])),
        )


_REGISTRY: Dict[str, Calendar] = {
    "NONE": Calendar("NONE", weekend=frozenset()),
    "WEEKENDS": Calendar("WEEKENDS"),
}


def register_calendar(cal: Calendar) -> None:
    _REGISTRY[cal.name] = cal


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown calendar {name!r}; registered: {sorted(_REGISTRY)}") from None
