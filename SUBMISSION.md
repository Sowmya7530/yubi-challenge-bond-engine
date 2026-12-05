# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Sree Sowmya Bainaboina
**Institution & Roll Identifier:** 23BCE9879
**GitHub Repository Link:** [https://github.com/Sowmya7530/yubi-challenge-bond-engine]
**Target Commit Hash:** [d213702c2eda972c5aac6c3c4e24d87255fcafca]

## 1. Problem Definition
Price fixed-income instruments deterministically and fast: convert term sheets (day-counts, roll rules, holidays, stubs) into exact cash flows, map yield<->price, report risk, and use price elasticity of demand to set a profit-maximising quote.

## 2. Solution Approach with use case
1. A desk loads term sheets (JSON) and a settlement date; it supplies a yield or clean price per bond.
2. The engine builds the schedule, accrued interest and cash flows, then returns clean/dirty price, yield, modified duration, convexity, DV01.
3. Curve view: price off a zero curve and solve the z-spread.
4. Quote view: fit investor demand to RFQ history and output the optimal offer, its yield and a confidence interval; sparse data falls back to a conservative markup, flagged `degraded`.
5. Portfolios use the vectorised batch path; a bad bond is quarantined, never fatal.

Trade-offs: `Decimal`/paise for cash flows (exactness) but floats for discounting (speed); street yield formula (market standard) over time-based discounting; schedules built once and reused across ticks.

## 3. User Interface Design
CLI (`price`, `cashflows`, `bench`, `demo`): JSON in, aligned tables out. No GUI; scriptable and reproducible.

## 4. System Architecture & Technical Approach
Dirty price `P = Σ CFᵢ (1+y/f)^-(w+i)`; clean = `P − AI`; `w` = remaining time to next coupon over the notional period; `AI = face·c·DCF(start, settle)`. Yield solve: Newton on a maintained bracket [−50%, 2000%] (price is strictly decreasing and convex, so one root), bisection whenever Newton leaves the bracket, Brent as final fallback. Duration/convexity are analytic.
Schedules are generated backwards from maturity, anchored on the maturity day (no day drift), with EOM rule, short-first-stub handling and ICMA notional periods. Day-counts use exact `Fraction`s.
Batch engine: CSR layout (flat cash-flow arrays plus offsets), `np.power` and `np.add.reduceat`; vectorised Newton with per-element brackets.
Elasticity: demand `E[Q|m] = exp(a − βm)` (m = markup in price points), fitted by Poisson IRLS with quasi-Poisson dispersion; ε = −βp. Profit `(m−c)e^{a−βm}` is maximised at `m* = c + 1/β`, clamped to a feasible band, with a CI from β's standard error.

## 5. Invariants, Concurrency & Edge Conditions
Tests in `tests/invariants` (INV1–9): round-trip |Δy|<1e-8; strict monotonicity in yield; par at y=coupon on coupon dates; clean+accrued=dirty; day-count non-negative and exactly additive (ACT bases); contiguous schedules with no date drift; bitwise determinism and scalar/batch parity <1e-12; edge cases; quote always within the feasible band.
Edge cases: leap-day/EOM rolls, settlement on a coupon date, stubs, zero-coupon, negative yields, matured bonds (typed error, never NaN), weekend/holiday payments, infeasible prices (NaN with a flag, never poisoning neighbours), degenerate demand data. Hypothesis checks 250 random bonds per property. Batch tables are immutable, hence thread-safe.
QuantLib oracle: clean price and accrued agree within 1e-5 (30/360, ICMA, incl. stub).

## 6. Empirical Benchmarks & Performance Metrics
Environment: 1 vCPU Xeon 2.1 GHz, 3 GB RAM, Python 3.12.3, NumPy 2.5.4, seed 7, 100k synthetic bonds (≈49 cash flows each, mixed conventions), settlement 2026-12-07.
- Batch yield→price (100k bonds): p50 56 ms, p95 61 ms, p99 63 ms ≈ 1.8M bonds/s.
- Batch price→yield: 1.97 s ≈ 51k bonds/s, 100% solved, max |Δy| 1e-12.
- Scalar per-bond pricing: p50 2.8 µs, p99 20 µs; batch is 12× faster than a scalar loop.
- Scalar/batch parity: max relative difference 4.4e-16.
- Schedule build (one-off): 486 µs/bond.

## 7. Trade-Off Analysis & Scalability Limits
Memory-for-speed: flat arrays cost ~24 B per cash flow (≈120 MB at 100k bonds). At 10× (1M bonds, ≈50M cash flows ≈ 1.2 GB) the bottlenecks are (a) pure-Python schedule building (~8 min), (b) array memory, (c) single-core `np.power`. Remediation: cache schedules by term-sheet signature, chunk the arrays, shard across processes, move schedule generation to Rust/NumPy dates, and use a streaming service so only changed yields are re-priced.
Not covered: embedded options (would need yield-to-worst or an option-adjusted lattice), long first coupons, floaters. ACT/365F bonds use the periodic-exponent (street) convention, not time-based discounting.

## 8. AI Assistance Audit Log
Tools: Claude (claude.ai) for scaffolding, code and tests; QuantLib 1.44 as an independent oracle.
1. **Stub-period bug.** The AI's first `w` divided remaining days by the stub's own length (91/122), not the notional period (91/181). Accrued matched QuantLib, but the clean price was off by 1.29. Diagnosis: the oracle failed only on the stub case; the fix is the notional-period denominator, with a regression test.
2. **Wrong par invariant.** The AI asserted par to 1e-6, but coupons round to paise (4.125→4.13), giving 100.052 on face 100. Fix: test at realistic face (₹10 lakh) and add an explicit rounding-bound test.
3. **Bad tests.** A finite-difference convexity check used h=1e-6 (cancellation noise); an assertion assumed no coupon-date shift under PRECEDING/MODIFIED_FOLLOWING. Both were test errors.
