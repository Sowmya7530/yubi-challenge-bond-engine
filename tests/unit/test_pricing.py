from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions import BusinessDayConvention, DayCount
from bondengine.instruments import Bond
from bondengine.pricing import (MaturedBondError, SolverError, ZeroCurve, prepare, price_from_curve,
                                price_from_yield, risk, solve_yield, z_spread)


def test_textbook_price_two_year_semiannual(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 1, 15))
    y, i = 0.05, 0.025
    expected = sum(3 / (1 + i) ** k for k in range(1, 5)) + 100 / (1 + i) ** 4
    assert price_from_yield(ctx, y).dirty == pytest.approx(expected, abs=1e-10)
    assert price_from_yield(ctx, y).accrued == 0.0


def test_par_when_yield_equals_coupon_on_coupon_date(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 7, 15))
    assert price_from_yield(ctx, 0.06).clean == pytest.approx(100.0, abs=1e-9)


def test_accrued_mid_period_30_360(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 4, 15))         # 90/180 of the 3.00 coupon
    assert ctx.accrued == pytest.approx(1.5, abs=1e-12)
    assert ctx.w == pytest.approx(0.5)


def test_settlement_on_coupon_date_pays_that_coupon_to_seller(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 7, 15))
    assert ctx.accrued == 0.0 and len(ctx.cashflows) == 3 and ctx.w == 1.0


def test_zero_coupon_bond():
    b = Bond("Z", Decimal(0), 2, date(2026, 1, 1), date(2029, 1, 1), bdc=BusinessDayConvention.UNADJUSTED, calendar="NONE")
    ctx = prepare(b, date(2026, 1, 1))
    assert ctx.cashflows == (0.0, 0.0, 0.0, 0.0, 0.0, 100.0)   # zero-valued coupon periods keep the period grid
    assert price_from_yield(ctx, 0.06).dirty == pytest.approx(100 / 1.03 ** 6, abs=1e-10)
    assert risk(ctx, 0.06).macaulay == pytest.approx(3.0, abs=1e-12)   # ZCB: Macaulay == maturity


def test_negative_yield_supported(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 1, 15))
    p = price_from_yield(ctx, -0.01).dirty
    assert p > 112 and solve_yield(ctx, dirty=p) == pytest.approx(-0.01, abs=1e-11)


def test_matured_bond_raises_not_nan(semi_6pct_2y):
    with pytest.raises(MaturedBondError):
        prepare(semi_6pct_2y, date(2028, 1, 15))
    with pytest.raises(MaturedBondError):
        prepare(semi_6pct_2y, date(2030, 1, 1))


def test_settlement_before_issue_rejected(semi_6pct_2y):
    with pytest.raises(MaturedBondError):
        prepare(semi_6pct_2y, date(2025, 12, 31))


def test_solver_rejects_impossible_prices(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 1, 15))
    for bad in (0.0, -5.0, float("nan"), float("inf"), 1e12):
        with pytest.raises(SolverError):
            solve_yield(ctx, dirty=bad)


def test_solver_arg_validation(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 1, 15))
    with pytest.raises(ValueError):
        solve_yield(ctx)
    with pytest.raises(ValueError):
        solve_yield(ctx, clean=100, dirty=100)


def test_out_of_range_yield_rejected(semi_6pct_2y):
    with pytest.raises(ValueError):
        price_from_yield(prepare(semi_6pct_2y, date(2026, 1, 15)), 25.0)


def test_duration_matches_finite_difference(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 3, 3))
    y, h = 0.07, 1e-4
    p = lambda v: price_from_yield(ctx, v).dirty
    fd_dur = -(p(y + h) - p(y - h)) / (2 * h) / p(y)
    fd_conv = (p(y + h) - 2 * p(y) + p(y - h)) / h ** 2 / p(y)
    r = risk(ctx, y)
    assert r.modified == pytest.approx(fd_dur, rel=1e-7)
    assert r.convexity == pytest.approx(fd_conv, rel=1e-6)
    assert r.dv01 == pytest.approx(r.modified * p(y) * 1e-4)


def test_curve_flat_forward_matches_closed_form():
    c = ZeroCurve.from_pct([1, 5], [6.0, 6.0])
    assert c.df(3.0) == pytest.approx(2.718281828459045 ** (-0.18), rel=1e-12)
    assert c.df(10.0) == pytest.approx(2.718281828459045 ** (-0.60), rel=1e-12)   # flat extrapolation
    assert c.df(0.0) == 1.0


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve((2.0, 1.0), (0.01, 0.02))


def test_z_spread_roundtrip(semi_6pct_2y):
    ctx = prepare(semi_6pct_2y, date(2026, 3, 3))
    curve = ZeroCurve.from_pct([0.5, 1, 2, 5], [5.0, 5.2, 5.5, 6.0])
    target = price_from_curve(ctx, curve, 0.0123)
    assert z_spread(ctx, curve, target) == pytest.approx(0.0123, abs=1e-10)


def test_stub_discount_exponent_uses_notional_period_regression():
    """Regression: first exponent for a short first coupon is remaining/NOTIONAL period
    (91/181 days), not remaining/stub length (91/122). Found via the QuantLib oracle."""
    b = Bond("STUB", Decimal("0.08"), 2, date(2026, 3, 1), date(2029, 1, 1), bdc=BusinessDayConvention.UNADJUSTED, calendar="NONE")
    ctx = prepare(b, date(2026, 4, 1))
    assert ctx.w == pytest.approx(91 / 181, abs=1e-12)
    assert ctx.exponents[1] - ctx.exponents[0] == 1.0
