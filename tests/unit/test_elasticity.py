import numpy as np
import pytest

from bondengine.elasticity import fit_demand, make_quote, optimal_markup, simulate_rfq


def test_fit_recovers_true_beta_within_ci():
    for seed in range(5):
        m, q = simulate_rfq(500, true_beta=2.5, q0=8.0, m_max=1.5, seed=seed)
        fit = fit_demand(m, q)
        assert fit.ok and abs(fit.beta - 2.5) < 4 * fit.se_beta


def test_ci_coverage_is_reasonable():
    hits = 0
    for seed in range(100):
        m, q = simulate_rfq(300, 2.0, 6.0, 1.5, seed=1000 + seed)
        f = fit_demand(m, q)
        lo, hi = f.beta_ci()
        hits += lo <= 2.0 <= hi
    assert 88 <= hits <= 100       # nominal 95%


def test_optimum_is_argmax_of_profit():
    m, q = simulate_rfq(2000, 3.0, 10.0, 2.0, seed=3)
    fit = fit_demand(m, q)
    cost = 0.1
    mk, _, deg, _ = optimal_markup(fit, cost, 0.0, 5.0, 0.3)
    grid = np.linspace(0.0, 5.0, 5001)
    profit = (grid - cost) * np.exp(fit.a - fit.beta * grid)
    assert not deg and abs(grid[np.argmax(profit)] - mk) < 2e-3


@pytest.mark.parametrize("n", [0, 1, 5, 9])
def test_sparse_data_degrades_gracefully(n):
    m, q = simulate_rfq(n, 2.0, 5.0, 1.0, seed=1) if n else (np.array([]), np.array([]))
    qt = make_quote(100.0, fit_demand(m, q), m_min=0.0, m_max=1.0, fallback=0.25)
    assert qt.degraded and qt.markup == 0.25 and 0.0 <= qt.markup <= 1.0


def test_degenerate_inputs_degrade():
    assert not fit_demand(np.full(50, 0.5), np.ones(50)).ok            # no markup variation
    assert not fit_demand(np.linspace(0, 1, 50), np.zeros(50)).ok      # zero volume
    flat = fit_demand(np.linspace(0, 1, 200), np.full(200, 5.0))
    assert make_quote(100.0, flat).degraded                            # no price sensitivity


def test_quote_always_inside_feasible_band():
    m, q = simulate_rfq(400, 50.0, 8.0, 1.0, seed=2)                  # very elastic -> optimum ~0.02
    qt = make_quote(99.0, fit_demand(m, q), cost=0.0, m_min=0.10, m_max=0.5)
    assert 0.10 <= qt.markup <= 0.5 and qt.offer_clean == pytest.approx(99.0 + qt.markup)


def test_nan_and_negative_observations_are_dropped():
    m, q = simulate_rfq(300, 2.0, 6.0, 1.0, seed=4)
    m2, q2 = np.append(m, [np.nan, 0.3]), np.append(q, [3.0, -1.0])
    assert fit_demand(m2, q2).n == 300


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        fit_demand(np.ones(5), np.ones(4))
