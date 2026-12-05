from datetime import date

from bondengine.conventions import BusinessDayConvention as B
from bondengine.conventions import Calendar, get_calendar


def test_weekend_following_and_preceding():
    cal = get_calendar("WEEKENDS")
    sat = date(2026, 10, 3)
    assert cal.adjust(sat, B.FOLLOWING) == date(2026, 10, 5)
    assert cal.adjust(sat, B.PRECEDING) == date(2026, 10, 2)
    assert cal.adjust(sat, B.UNADJUSTED) == sat


def test_modified_following_does_not_cross_month():
    cal = get_calendar("WEEKENDS")
    sat_eom = date(2026, 10, 31)
    assert sat_eom.weekday() == 5
    assert cal.adjust(sat_eom, B.FOLLOWING) == date(2026, 11, 2)
    assert cal.adjust(sat_eom, B.MODIFIED_FOLLOWING) == date(2026, 10, 30)


def test_holiday_chain_adjacent_to_weekend():
    cal = Calendar("X", holidays=frozenset({date(2026, 10, 2), date(2026, 10, 5)}))  # Fri + Mon
    assert cal.adjust(date(2026, 10, 2), B.FOLLOWING) == date(2026, 10, 6)


def test_none_calendar_never_adjusts():
    assert get_calendar("NONE").adjust(date(2026, 10, 3), B.FOLLOWING) == date(2026, 10, 3)
