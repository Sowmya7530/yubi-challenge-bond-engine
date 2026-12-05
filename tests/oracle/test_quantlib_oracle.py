"""Cross-check against QuantLib (test-time only; skipped if not installed, never a runtime dependency)."""
from datetime import date
from decimal import Decimal

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine.conventions import BusinessDayConvention as B
from bondengine.conventions import DayCount
from bondengine.instruments import Bond
from bondengine.pricing import prepare, price_from_yield, risk

QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qldate(d):
    return ql.Date(d.day, d.month, d.year)


def ql_bond(b, dc):
    sched = ql.Schedule(qldate(b.issue_date), qldate(b.maturity_date), ql.Period(QL_FREQ[b.freq]),
                        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, b.eom)
    if dc is DayCount.ACT_ACT_ICMA:
        counter = ql.ActualActual(ql.ActualActual.ISMA, sched)
    else:
        counter = ql.Thirty360(ql.Thirty360.BondBasis)
    bond = ql.FixedRateBond(0, 100.0, sched, [float(b.coupon_rate)], counter, ql.Unadjusted, 100.0, qldate(b.issue_date))
    return bond, counter


CASES = [
    (date(2024, 3, 15), date(2034, 3, 15), 2, "0.0825", date(2026, 5, 20)),
    (date(2025, 1, 10), date(2030, 1, 10), 4, "0.0910", date(2026, 12, 7)),
    (date(2022, 6, 30), date(2032, 6, 30), 1, "0.0700", date(2027, 2, 3)),
    (date(2026, 3, 1), date(2029, 1, 1), 2, "0.0800", date(2026, 4, 1)),      # short first stub
    (date(2025, 9, 25), date(2029, 9, 25), 12, "0.1050", date(2026, 12, 7)),
]


@pytest.mark.parametrize("dc", [DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA])
@pytest.mark.parametrize("issue,mat,f,cpn,settle", CASES)
@pytest.mark.parametrize("y", [0.03, 0.0825, 0.12])
def test_clean_price_and_accrued_match_quantlib(dc, issue, mat, f, cpn, settle, y):
    b = Bond("Q", Decimal(cpn), f, issue, mat, day_count=dc, face=Decimal("10000000"), bdc=B.UNADJUSTED, calendar="NONE")
    ctx = prepare(b, settle)
    ours = price_from_yield(ctx, y)
    qb, counter = ql_bond(b, dc)
    sd = qldate(settle)
    ql.Settings.instance().evaluationDate = sd
    qclean = qb.cleanPrice(y, counter, ql.Compounded, QL_FREQ[f], sd)
    qacc = qb.accruedAmount(sd)
    assert ours.accrued == pytest.approx(qacc, abs=1e-6)          # face Rs 1 crore: paise rounding is ~1e-9 per 100
    assert ours.clean == pytest.approx(qclean, abs=1e-5)
