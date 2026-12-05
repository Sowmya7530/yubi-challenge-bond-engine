from datetime import date

import numpy as np
import pytest

from bondengine.batch import build_table
from bondengine.conventions import get_calendar
from bondengine.pricing import prepare, price_from_yield, risk, solve_yield
from bondengine.universe import generate_universe

SETTLE = date(2026, 12, 7)


@pytest.fixture(scope="module")
def universe():
    bonds = generate_universe(600, SETTLE, seed=123)
    table, rej = build_table(bonds, SETTLE)
    return bonds, table


def test_scalar_batch_price_parity(universe):
    bonds, table = universe
    y = np.random.default_rng(1).uniform(-0.02, 0.30, table.n)
    batch = table.dirty_from_yield(y)
    for b, yy, bp in zip(bonds, y, batch):
        ctx = prepare(b, SETTLE, get_calendar(b.calendar))
        assert price_from_yield(ctx, float(yy)).dirty == pytest.approx(bp, rel=1e-12)


def test_scalar_batch_yield_parity(universe):
    bonds, table = universe
    y = np.random.default_rng(2).uniform(0.01, 0.25, table.n)
    prices = table.dirty_from_yield(y)
    by, ok = table.yield_from_dirty(prices)
    assert ok.all() and np.max(np.abs(by - y)) < 1e-9
    for b, p, v in list(zip(bonds, prices, by))[:80]:
        ctx = prepare(b, SETTLE, get_calendar(b.calendar))
        assert solve_yield(ctx, dirty=float(p)) == pytest.approx(v, abs=1e-10)


def test_scalar_batch_risk_parity(universe):
    bonds, table = universe
    y = np.full(table.n, 0.08)
    r = table.risk(y)
    for i, b in enumerate(bonds[:60]):
        s = risk(prepare(b, SETTLE, get_calendar(b.calendar)), 0.08)
        assert s.modified == pytest.approx(r["modified"][i], rel=1e-12)
        assert s.convexity == pytest.approx(r["convexity"][i], rel=1e-12)
        assert s.dv01 == pytest.approx(r["dv01"][i], rel=1e-12)


def test_infeasible_prices_do_not_poison_neighbours(universe):
    _, table = universe
    y = np.full(table.n, 0.07)
    p = table.dirty_from_yield(y)
    p[3], p[4], p[5] = -1.0, np.nan, 1e12
    out, ok = table.yield_from_dirty(p)
    assert not ok[3] and not ok[4] and not ok[5]
    assert np.isnan(out[3:6]).all()
    good = np.delete(np.arange(table.n), [3, 4, 5])
    assert ok[good].all() and np.allclose(out[good], 0.07, atol=1e-9)


def test_matured_bonds_quarantined_or_raise():
    bonds = generate_universe(50, SETTLE, seed=5)
    with pytest.raises(ValueError):
        build_table(bonds, date(2060, 1, 1))
    from bondengine.instruments import Bond
    from decimal import Decimal
    bad = Bond("OLD", Decimal("0.05"), 2, date(2010, 1, 1), date(2020, 1, 1))
    table, rej = build_table(bonds + [bad], SETTLE, on_error="skip")
    assert [r[0] for r in rej] == ["OLD"] and table.n == 50


def test_shape_and_range_validation(universe):
    _, table = universe
    with pytest.raises(ValueError):
        table.dirty_from_yield(np.zeros(table.n - 1))
    with pytest.raises(ValueError):
        table.dirty_from_yield(np.full(table.n, 50.0))


def test_determinism_bitwise(universe):
    _, table = universe
    y = np.random.default_rng(9).uniform(0.02, 0.2, table.n)
    assert table.dirty_from_yield(y).tobytes() == table.dirty_from_yield(y).tobytes()
