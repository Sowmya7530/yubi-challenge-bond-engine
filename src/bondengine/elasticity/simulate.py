"""Synthetic RFQ / order-flow generator (seeded; used for tests, demo and benchmarks)."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def simulate_rfq(
    n: int, true_beta: float, q0: float, m_max: float = 1.0, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Markups ``m`` (price points over fair value) and executed lots ``Q ~ Poisson(q0 e^{-beta m})``."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.0, m_max, size=n)
    q = rng.poisson(q0 * np.exp(-true_beta * m)).astype(float)
    return m, q
