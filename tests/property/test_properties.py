"""Hypothesis property tests over randomly generated term sheets."""
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from bondengine.batch import BatchTable
from bondengine.conventions import BusinessDayConvention, DayCount, get_calendar
from bondengine.instruments import Bond
from bondengine.pricing import MaturedBondError, prepare, price_from_yield, solve_yield

SET = settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def bonds_and_settle(draw):
    issue = date(2015, 1, 1) + timedelta(days=draw(st.integers(0, 4000)))
    tenor = draw(st.integers(40, 9000))
    mat = issue + timedelta(days=tenor)
    settle = issue + timedelta(days=draw(st.integers(0, tenor - 1)))
    bond = Bond(
        isin="H",
        coupon_rate=Decimal(draw(st.integers(0, 1500))) / Decimal(10000),
        freq=draw(st.sampled_from([1, 2, 4, 12])),
        issue_date=issue, maturity_date=mat,
        day_count=draw(st.sampled_from(list(DayCount))),
        bdc=draw(st.sampled_from(list(BusinessDayConvention))),
        calendar="WEEKENDS",
        eom=draw(st.booleans()),
    )
    return bond, settle


yields = st.floats(-0.05, 0.40, allow_nan=False)


@SET
@given(bonds_and_settle(), yields)
def test_price_yield_roundtrip(bs, y):
    bond, settle = bs
    ctx = prepare(bond, settle, get_calendar("WEEKENDS"))
    p = price_from_yield(ctx, y).dirty
    assume(p > 1e-6)
    assert solve_yield(ctx, dirty=p) == pytest.approx(y, abs=1e-8)


@SET
@given(bonds_and_settle(), yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    bond, settle = bs
    ctx = prepare(bond, settle, get_calendar("WEEKENDS"))
    assert price_from_yield(ctx, y + dy).dirty < price_from_yield(ctx, y).dirty


@SET
@given(bonds_and_settle(), yields)
def test_clean_plus_accrued_equals_dirty_and_accrued_bounded(bs, y):
    bond, settle = bs
    ctx = prepare(bond, settle, get_calendar("WEEKENDS"))
    r = price_from_yield(ctx, y)
    assert r.clean + r.accrued == pytest.approx(r.dirty, abs=1e-12)
    assert 0.0 <= r.accrued <= ctx.cashflows[0] + 1e-9     # never exceeds the coupon being accrued
    assert 0.0 < ctx.w <= 1.0


@SET
@given(bonds_and_settle(), yields)
def test_convexity_positive_and_duration_bounded_by_life(bs, y):
    from bondengine.pricing import risk
    bond, settle = bs
    ctx = prepare(bond, settle, get_calendar("WEEKENDS"))
    r = risk(ctx, y)
    life = ctx.exponents[-1] / ctx.freq
    assert r.convexity > 0 and 0 < r.macaulay <= life + 1e-9


@SET
@given(st.lists(st.tuples(bonds_and_settle(), yields), min_size=1, max_size=8))
def test_scalar_batch_parity_arbitrary_mixes(items):
    ctxs, ys = [], []
    for (bond, settle), y in items:
        ctxs.append(prepare(bond, settle, get_calendar("WEEKENDS")))
        ys.append(y)
    table = BatchTable.from_contexts(ctxs)
    batch = table.dirty_from_yield(np.array(ys))
    for c, y, b in zip(ctxs, ys, batch):
        assert price_from_yield(c, y).dirty == pytest.approx(b, rel=1e-12)
