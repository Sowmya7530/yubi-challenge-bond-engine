"""Profit-maximising quote.

Per-lot margin is (m - c) where c is the dealer's unit carry/risk cost (price points).
Maximise  pi(m) = (m - c) * exp(a - beta m)   =>   m* = c + 1/beta   (strictly concave in m
on m > c - 1/beta, so clamping to the feasible band [m_min, m_max] is optimal).
If the fit is unreliable (sparse data, beta <= 0, relative s.e. > 50%) the quote *degrades
gracefully* to a conservative fallback markup and says so.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..pricing.context import PricingContext
from ..pricing.yieldcalc import price_from_yield, solve_yield
from .demand_model import DemandFit


@dataclass(frozen=True)
class Quote:
    fair_clean: float
    markup: float
    offer_clean: float
    expected_lots: float
    expected_profit: float
    elasticity: float
    markup_ci: tuple
    degraded: bool
    reason: str = ""
    offer_yield: Optional[float] = None


def optimal_markup(fit: DemandFit, cost: float, m_min: float, m_max: float, fallback: float):
    """Returns ``(markup, ci, degraded, reason)``."""
    if not (m_min <= m_max):
        raise ValueError("m_min must be <= m_max")
    clamp = lambda x: min(max(x, m_min), m_max)
    if not fit.ok:
        return clamp(fallback), (m_min, m_max), True, fit.reason
    if fit.beta <= 1e-9:
        return clamp(fallback), (m_min, m_max), True, "non-positive price sensitivity"
    if fit.se_beta / fit.beta > 0.5:
        return clamp(fallback), (m_min, m_max), True, "price sensitivity too uncertain"
    lo_b, hi_b = fit.beta_ci()
    ci = (clamp(cost + 1.0 / hi_b), clamp(cost + 1.0 / lo_b) if lo_b > 1e-9 else m_max)
    return clamp(cost + 1.0 / fit.beta), ci, False, ""


def make_quote(
    fair_clean: float,
    fit: DemandFit,
    cost: float = 0.0,
    m_min: float = 0.0,
    m_max: float = 2.0,
    fallback: float = 0.25,
    ctx: Optional[PricingContext] = None,
) -> Quote:
    m, ci, degraded, reason = optimal_markup(fit, cost, m_min, m_max, fallback)
    offer = fair_clean + m
    lots = fit.volume(m) if fit.ok else float("nan")
    profit = (m - cost) * lots if fit.ok else float("nan")
    eps = (fit.beta * offer) if fit.ok else float("nan")
    oy = None
    if ctx is not None:
        oy = solve_yield(ctx, clean=offer)
    return Quote(fair_clean, m, offer, lots, profit, eps, ci, degraded, reason, oy)
