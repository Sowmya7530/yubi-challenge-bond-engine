from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions import BusinessDayConvention, DayCount
from bondengine.instruments import Bond


@pytest.fixture
def semi_6pct_2y() -> Bond:
    return Bond("T-6-2Y", Decimal("0.06"), 2, date(2026, 1, 15), date(2028, 1, 15),
                day_count=DayCount.THIRTY_360, bdc=BusinessDayConvention.UNADJUSTED, calendar="NONE")
