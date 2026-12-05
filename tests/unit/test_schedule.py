from datetime import date
from decimal import Decimal

from bondengine.conventions import BusinessDayConvention, DayCount
from bondengine.instruments import Bond
from bondengine.schedule import add_months, build_schedule


def test_add_months_no_day_drift():
    anchor = date(2026, 8, 31)
    assert add_months(anchor, -6) == date(2026, 2, 28)
    assert add_months(anchor, -12) == date(2025, 8, 31)       # anchored, not iterated


def test_add_months_eom_rule_only_when_anchor_is_month_end():
    assert add_months(date(2026, 8, 31), -6, eom=True) == date(2026, 2, 28)
    assert add_months(date(2026, 8, 30), -6, eom=True) == date(2026, 2, 28)  # clamped, same either way
    assert add_months(date(2026, 4, 30), 1, eom=True) == date(2026, 5, 31)   # EOM rolls to month end
    assert add_months(date(2026, 4, 30), 1, eom=False) == date(2026, 5, 30)


def test_leap_day_anchor():
    assert add_months(date(2028, 2, 29), 12) == date(2029, 2, 28)
    assert add_months(date(2028, 2, 29), 48) == date(2032, 2, 29)


def mk(**kw):
    base = dict(isin="X", coupon_rate=Decimal("0.08"), freq=2, issue_date=date(2026, 1, 1),
                maturity_date=date(2029, 1, 1), day_count=DayCount.ACT_ACT_ICMA,
                bdc=BusinessDayConvention.UNADJUSTED, calendar="NONE")
    base.update(kw)
    return Bond(**base)


def test_regular_schedule_contiguous_and_sums():
    b = mk()
    ps = build_schedule(b)
    assert len(ps) == 6
    assert ps[0].start == b.issue_date and ps[-1].end == b.maturity_date and ps[-1].is_last
    assert all(a.end == c.start for a, c in zip(ps, ps[1:]))
    assert sum(p.coupon for p in ps) == Decimal("24.00")


def test_short_first_stub_uses_notional_reference_period():
    b = mk(issue_date=date(2026, 3, 1), maturity_date=date(2029, 1, 1))
    ps = build_schedule(b)
    first = ps[0]
    assert first.start == date(2026, 3, 1) and first.end == date(2026, 7, 1)
    assert first.ref_start == date(2026, 1, 1) and first.ref_end == date(2026, 7, 1)
    assert first.coupon < Decimal("4.00")          # short stub pays less than a full coupon
    assert all(p.coupon == Decimal("4.00") for p in ps[1:])


def test_payment_dates_are_adjusted_but_accrual_dates_are_not():
    b = mk(issue_date=date(2026, 4, 3), maturity_date=date(2027, 10, 3), bdc=BusinessDayConvention.FOLLOWING, calendar="WEEKENDS")
    ps = build_schedule(b)
    sat = [p for p in ps if p.end.weekday() == 5]
    assert sat and all(p.pay_date.weekday() < 5 and p.pay_date > p.end for p in sat)


def test_trim_after_matches_full_schedule_tail():
    b = mk(maturity_date=date(2046, 1, 1))
    settle = date(2040, 5, 5)
    full = [p for p in build_schedule(b) if p.end > settle]
    trimmed = [p for p in build_schedule(b, trim_after=settle) if p.end > settle]
    assert full == trimmed


def test_tenor_shorter_than_one_period_is_single_stub():
    b = mk(issue_date=date(2026, 1, 1), maturity_date=date(2026, 4, 1))
    ps = build_schedule(b)
    assert len(ps) == 1 and ps[0].is_last
