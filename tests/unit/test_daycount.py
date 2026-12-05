from datetime import date
from fractions import Fraction

import pytest

from bondengine.conventions import DayCount, year_fraction_exact


def yf(dc, a, b, **kw):
    return year_fraction_exact(dc, a, b, **kw)


def test_30_360_us_vs_european_differ_on_31st():
    a, b = date(2026, 1, 29), date(2026, 3, 31)
    assert yf(DayCount.THIRTY_360, a, b) == Fraction(62, 360)      # US keeps 31
    assert yf(DayCount.THIRTY_E_360, a, b) == Fraction(61, 360)    # European clamps to 30


def test_30_360_end_of_month_rule():
    assert yf(DayCount.THIRTY_360, date(2026, 1, 31), date(2026, 3, 31)) == Fraction(60, 360)


def test_act_365f_leap_year_gives_more_than_one():
    assert yf(DayCount.ACT_365F, date(2028, 1, 1), date(2029, 1, 1)) == Fraction(366, 365)


def test_act_360():
    assert yf(DayCount.ACT_360, date(2026, 1, 1), date(2026, 7, 1)) == Fraction(181, 360)


def test_act_act_isda_spans_leap_boundary():
    got = yf(DayCount.ACT_ACT_ISDA, date(2027, 7, 1), date(2028, 7, 1))
    assert got == Fraction(184, 365) + Fraction(182, 366)


def test_act_act_isda_full_years_are_integers():
    assert yf(DayCount.ACT_ACT_ISDA, date(2026, 1, 1), date(2030, 1, 1)) == 4


def test_icma_regular_period_is_one_over_freq():
    r = dict(ref_start=date(2026, 1, 15), ref_end=date(2026, 7, 15), freq=2)
    assert yf(DayCount.ACT_ACT_ICMA, date(2026, 1, 15), date(2026, 7, 15), **r) == Fraction(1, 2)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        yf(DayCount.ACT_ACT_ICMA, date(2026, 1, 1), date(2026, 2, 1))


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        yf(DayCount.ACT_365F, date(2026, 2, 1), date(2026, 1, 1))


def test_zero_length_is_zero_everywhere():
    d = date(2026, 5, 5)
    for dc in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA):
        assert yf(dc, d, d) == 0
