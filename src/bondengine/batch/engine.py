"""Vectorised batch engine.

Cash flows of all bonds are flattened into contiguous float64 arrays (CSR layout:
``offsets[i]`` is the first cash flow of bond i).  Pricing is then a handful of NumPy
passes: gather base -> power -> ``np.add.reduceat``.  Schedules are static per
(bond, settlement) so they are built once and re-used across market ticks; this is where
the throughput comes from.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..conventions import get_calendar
from ..instruments.bond import Bond
from ..pricing.context import MaturedBondError, PricingContext, prepare
from ..pricing.yieldcalc import Y_HI, Y_LO

_NP = dict(over="ignore", invalid="ignore", divide="ignore")


@dataclass(frozen=True)
class BatchTable:
    isins: Tuple[str, ...]
    freq: np.ndarray        # (n,) float64
    accrued: np.ndarray     # (n,) per 100 face
    cf: np.ndarray          # (m,) flattened cash flows per 100 face
    exps: np.ndarray        # (m,) exponents in coupon periods
    offsets: np.ndarray     # (n,) int64 start index of each bond
    idx: np.ndarray         # (m,) bond index of each cash flow

    @property
    def n(self) -> int:
        return len(self.isins)

    @classmethod
    def from_contexts(cls, ctxs: Sequence[PricingContext]) -> "BatchTable":
        if not ctxs:
            raise ValueError("empty batch")
        counts = np.fromiter((len(c.cashflows) for c in ctxs), dtype=np.int64, count=len(ctxs))
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
        cf = np.concatenate([np.asarray(c.cashflows) for c in ctxs])
        exps = np.concatenate([np.asarray(c.exponents) for c in ctxs])
        return cls(
            isins=tuple(c.isin for c in ctxs),
            freq=np.fromiter((c.freq for c in ctxs), dtype=np.float64, count=len(ctxs)),
            accrued=np.fromiter((c.accrued for c in ctxs), dtype=np.float64, count=len(ctxs)),
            cf=cf, exps=exps, offsets=offsets,
            idx=np.repeat(np.arange(len(ctxs)), counts),
        )

    # ---- pricing -------------------------------------------------------------------
    def _terms(self, y: np.ndarray):
        base = 1.0 + y / self.freq
        with np.errstate(**_NP):
            pv = self.cf * np.power(base[self.idx], -self.exps)
        return base, pv

    def dirty_from_yield(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.n,):
            raise ValueError(f"expected yields of shape ({self.n},)")
        if np.any((y < Y_LO) | (y > Y_HI)):
            raise ValueError(f"yield outside supported range [{Y_LO}, {Y_HI}]")
        _, pv = self._terms(y)
        return np.add.reduceat(pv, self.offsets)

    def clean_from_yield(self, y: np.ndarray) -> np.ndarray:
        return self.dirty_from_yield(y) - self.accrued

    def _price_and_slope(self, y: np.ndarray):
        base, pv = self._terms(y)
        p = np.add.reduceat(pv, self.offsets)
        with np.errstate(**_NP):
            d = -np.add.reduceat(self.exps * pv, self.offsets) / (self.freq * base)
        return p, d

    def yield_from_dirty(self, dirty: np.ndarray, tol: float = 1e-12, max_iter: int = 100):
        """Vectorised safeguarded Newton (same algorithm as the scalar solver).

        Returns ``(yields, ok)``.  Entries that cannot be solved (price outside the bracket
        or non-positive) are NaN with ``ok == False``; they never poison other entries."""
        target = np.asarray(dirty, dtype=np.float64)
        n = self.n
        lo = np.full(n, Y_LO)
        hi = np.full(n, Y_HI)
        p_lo, _ = self._price_and_slope(lo)
        p_hi, _ = self._price_and_slope(hi)
        ok = np.isfinite(target) & (target > 0) & (p_hi <= target) & (target <= p_lo)
        y = np.full(n, 0.08)
        done = ~ok
        for _ in range(max_iter):
            if done.all():
                break
            p, d = self._price_and_slope(y)
            r = p - target
            lo = np.where((r > 0) & ~done, y, lo)
            hi = np.where((r <= 0) & ~done, y, hi)
            with np.errstate(**_NP):
                y_new = y - r / d
            bad = ~np.isfinite(y_new) | (y_new <= lo) | (y_new >= hi)
            y_new = np.where(bad, 0.5 * (lo + hi), y_new)
            conv = np.abs(y_new - y) < tol
            y = np.where(done, y, y_new)
            done = done | conv
        out = np.where(ok & done, y, np.nan)
        return out, ok & done

    def risk(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        base, pv = self._terms(y)
        dirty = np.add.reduceat(pv, self.offsets)
        f = self.freq
        mac = np.add.reduceat(self.exps * pv, self.offsets) / (f * dirty)
        mod = mac / base
        conv = np.add.reduceat(self.exps * (self.exps + 1) * pv, self.offsets) / (f * f * base * base * dirty)
        return {"macaulay": mac, "modified": mod, "convexity": conv, "dv01": mod * dirty * 1e-4}


def build_table(
    bonds: Sequence[Bond],
    settle: date,
    on_error: str = "raise",
) -> Tuple[BatchTable, List[Tuple[str, str]]]:
    """Prepare all bonds for ``settle``. ``on_error='skip'`` quarantines matured/invalid
    bonds and reports them as ``(isin, reason)`` instead of failing the whole batch."""
    if on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'")
    ctxs: List[PricingContext] = []
    rejects: List[Tuple[str, str]] = []
    for b in bonds:
        try:
            ctxs.append(prepare(b, settle, get_calendar(b.calendar)))
        except (MaturedBondError, KeyError) as e:
            if on_error == "raise":
                raise
            rejects.append((b.isin, str(e)))
    return BatchTable.from_contexts(ctxs), rejects
