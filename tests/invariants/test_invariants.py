"""Named system invariants (referenced one-to-one from SUBMISSION.md)."""
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine.batch import build_table
from bondengine.conventions import BusinessDayConvention as B
from bondengine.conventions import DayCount, get_calendar, year_fraction_exact
from bondengine.elasticity import fit_demand, make_quote, simulate_rfq
from bondengine.instruments import Bond
from bondengine.pricing import MaturedBondError, prepare, price_from_yield, solve_yield
from bondengine.schedule import build_schedule
from bondengine.universe import generate_universe

SETTLE = date(2026, 12, 7)
UNIVERSE = generate_universe(400, SETTLE, seed=99)
CTX = [prepare(b, SETTLE, get_calendar(b.calendar)) for b in UNIVERSE]


def test_INV1_price_yield_roundtrip_1e8():
    rng = np.random.default_rng(0)
    for c in CTX:
        y = float(rng.uniform(-0.01, 0.35))
        assert solve_yield(c, dirty=price_from_yield(c, y).dirty) == pytest.approx(y, abs=1e-8)


def test_INV2_price_monotone_decreasing_in_yield():
    grid = np.linspace(-0.05, 0.5, 60)
    for c in CTX[:150]:
        p = [price_from_yield(c, float(y)).dirty for y in grid]
        assert all(a > b for a, b in zip(p, p[1:]))


def test_INV3_par_when_yield_equals_coupon_on_coupon_date():
    # Realistic face (Rs 10 lakh): paise rounding of coupons is then <= ~1e-5 per 100 of par.
    for dc in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA):
        for f in (1, 2, 4, 12):
            b = Bond("P", Decimal("0.0825"), f, date(2024, 3, 15), date(2034, 3, 15), day_count=dc,
                     face=Decimal("1000000"), bdc=B.UNADJUSTED, calendar="NONE")
            p = prepare(b, date(2027, 3, 15))
            assert price_from_yield(p, 0.0825).clean == pytest.approx(100.0, abs=1e-4), (dc, f)


def test_INV3b_par_is_exact_when_coupons_need_no_rounding():
    b = Bond("P", Decimal("0.08"), 2, date(2024, 3, 15), date(2034, 3, 15), day_count=DayCount.THIRTY_360,
             bdc=B.UNADJUSTED, calendar="NONE")                       # 100 * 8% / 2 = 4.00 exactly
    assert price_from_yield(prepare(b, date(2027, 3, 15)), 0.08).clean == pytest.approx(100.0, abs=1e-9)


def test_INV3c_paise_rounding_error_is_bounded_on_tiny_face():
    b = Bond("P", Decimal("0.0825"), 2, date(2024, 3, 15), date(2034, 3, 15), day_count=DayCount.THIRTY_360,
             bdc=B.UNADJUSTED, calendar="NONE")                       # 4.125 -> 4.13: documented, bounded
    n = len(prepare(b, date(2027, 3, 15)).cashflows)
    assert abs(price_from_yield(prepare(b, date(2027, 3, 15)), 0.0825).clean - 100.0) <= 0.005 * n


def test_INV4_clean_plus_accrued_is_dirty():
    for c in CTX:
        r = price_from_yield(c, 0.07)
        assert r.clean + r.accrued == pytest.approx(r.dirty, abs=1e-12)


def test_INV5_daycount_nonnegative_and_additive():
    rng = np.random.default_rng(1)
    for dc in (DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA):
        for _ in range(500):
            a = date(2000, 1, 1) + timedelta(days=int(rng.integers(0, 9000)))
            b = a + timedelta(days=int(rng.integers(0, 1500)))
            c = b + timedelta(days=int(rng.integers(0, 1500)))
            ab, bc, ac = (year_fraction_exact(dc, *p) for p in ((a, b), (b, c), (a, c)))
            assert ab >= 0 and bc >= 0 and ab + bc == ac           # exact rational equality


def test_INV6_cashflows_sum_to_principal_plus_coupons_no_date_drift():
    for b in UNIVERSE[:200]:
        ps = build_schedule(b, get_calendar(b.calendar))
        assert ps[0].start == b.issue_date and ps[-1].end == b.maturity_date
        assert all(x.end == y.start for x, y in zip(ps, ps[1:]))          # contiguous: no gaps/overlaps
        assert all(abs((p.pay_date - p.end).days) <= 3 for p in ps)       # weekend-only calendar: shift <= 3 days
        assert all(p.pay_date.weekday() < 5 for p in ps if b.bdc is not B.UNADJUSTED)
        assert all(p.pay_date >= p.end for p in ps if b.bdc is B.FOLLOWING)
        assert all(p.pay_date == p.end for p in ps if b.bdc is B.UNADJUSTED)
        total = sum(p.coupon for p in ps)
        # rounding to paise per coupon: aggregate must stay within half a paisa per period of the exact total
        exact = sum(
            b.face * b.coupon_rate * Decimal(fr.numerator) / Decimal(fr.denominator)
            for fr in (year_fraction_exact(b.day_count, p.start, p.end, ref_start=p.ref_start, ref_end=p.ref_end, freq=b.freq) for p in ps)
        )
        assert abs(total - exact) <= Decimal("0.005") * len(ps)


def test_INV7_determinism_and_scalar_batch_parity():
    table, _ = build_table(UNIVERSE, SETTLE)
    y = np.random.default_rng(5).uniform(0.02, 0.2, table.n)
    a, b = table.dirty_from_yield(y), table.dirty_from_yield(y)
    assert a.tobytes() == b.tobytes()                                       # bitwise deterministic
    scalar = np.array([price_from_yield(c, float(v)).dirty for c, v in zip(CTX, y)])
    assert np.max(np.abs(a - scalar) / scalar) < 1e-12                      # scalar/vector parity


def test_INV8_edge_cases():
    # leap-day maturity, EOM roll, settlement on coupon date, stub, negative yield, zero coupon
    b = Bond("L", Decimal("0.07"), 2, date(2024, 2, 29), date(2032, 2, 29), bdc=B.UNADJUSTED, calendar="NONE", eom=True)
    ps = build_schedule(b)
    assert [p.end for p in ps][:3] == [date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31)]
    c = prepare(b, date(2026, 8, 31))
    assert c.accrued == 0 and price_from_yield(c, 0.07).clean == pytest.approx(100.0, abs=0.5)
    stub = Bond("S", Decimal("0.07"), 2, date(2026, 3, 1), date(2029, 1, 1), bdc=B.UNADJUSTED, calendar="NONE")
    assert 0 < prepare(stub, date(2026, 4, 1)).accrued < 3.5
    with pytest.raises(MaturedBondError):
        prepare(stub, stub.maturity_date)
    z = prepare(Bond("Z", Decimal(0), 1, date(2026, 1, 1), date(2031, 1, 1)), date(2026, 6, 1))
    assert price_from_yield(z, -0.02).dirty > 100.0


def test_INV8b_weekend_and_holiday_payment_dates():
    cal = get_calendar("WEEKENDS")
    b = Bond("W", Decimal("0.08"), 4, date(2026, 1, 3), date(2028, 1, 3), bdc=B.MODIFIED_FOLLOWING)
    for p in build_schedule(b, cal):
        assert cal.is_business_day(p.pay_date) and (p.pay_date - p.end).days in range(-3, 4)


def test_INV9_elasticity_quote_feasible_and_graceful():
    for n, beta in ((0, 2), (3, 2), (50, 2), (400, 2), (400, 40), (400, 0.01)):
        m, q = simulate_rfq(n, beta, 6.0, 1.0, seed=n) if n else (np.array([]), np.array([]))
        qt = make_quote(100.0, fit_demand(m, q), cost=0.05, m_min=0.05, m_max=0.8, fallback=0.3)
        assert 0.05 <= qt.markup <= 0.8 and np.isfinite(qt.offer_clean)
        if n < 10:
            assert qt.degraded
