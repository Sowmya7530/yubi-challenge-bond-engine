# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput pricing for fixed-rate bonds (Indian-market conventions), with a
**demand-elasticity quoting layer** (profit-maximising offer under a fitted price-elasticity model).

## One command

```bash
make run            # local (needs Python 3.12 + `make install`)
# or, fully containerised:
make docker         # docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```
Runs end-to-end on the sample data in ~15 s: term sheets -> prices/risk -> adjusted cash-flow schedule ->
curve pricing & z-spread -> elasticity-based quote (ample vs sparse data) -> batch benchmark.

Other commands: `make test` (103 tests), `make bench` (100k-bond benchmark, ~1 min), `make docker-test`.

## Execution flow

```
term sheet (JSON) --> Bond (validated, Decimal) --> schedule/generator  (backward from maturity, EOM, stubs,
                                                                          business-day-adjusted pay dates)
                  --> pricing/context.prepare(settle)   (cash flows per 100 face, exponents w+i, accrued)
                       |-- pricing/yieldcalc   scalar reference: price<->yield (safeguarded Newton, Brent fallback), risk
                       |-- pricing/curve       zero curve (log-linear DF), curve price, z-spread
                       '-- batch/engine        flat CSR arrays + NumPy: vectorised price, yield, risk
market data / RFQ history --> elasticity/demand_model (Poisson GLM) --> elasticity/optimal_quote (m* = c + 1/beta)
```

## CLI

```bash
python -m bondengine price --termsheets data/sample/term_sheets.json --settle 2026-12-07 \
       --calendar-file data/sample/calendar_india_sample.json
python -m bondengine cashflows --termsheets data/sample/term_sheets.json --isin IN-CORP-2 --settle 2026-12-07
python -m bondengine bench --n 100000
```
Term-sheet fields: `isin, coupon_pct, freq (1|2|4|12), issue_date, maturity_date, day_count
(30/360 | 30E/360 | ACT/365F | ACT/360 | ACT/ACT ISDA | ACT/ACT ICMA), bdc, calendar, eom, face`, plus a market
quote `yield_pct` **or** `clean_price`. A bad bond yields an `ERROR` row; it never aborts the batch.

## Repository map

`src/bondengine/{conventions,instruments,schedule,pricing,batch,elasticity}` · `tests/{unit,property,invariants,oracle}`
· `bench/benchmark.py` · `data/sample/` · `requirements.lock` (exact pins) · `Dockerfile`.

QuantLib is used **only** as a test-time oracle (`pip install -r requirements-oracle.lock`); tests skip it if absent.

## Conventions & known limits

* Prices per 100 face. Street (SIA) yield formula: exponent `w + i` in coupon periods, `w` = remaining time to next
  coupon / notional regular period. Matches QuantLib to 1e-5 for 30/360 and ACT/ACT ICMA (incl. short first stub).
* Coupons/accrued are quantised to paise (ROUND_HALF_UP) in `Decimal`; floats are used only for discounting.
* Not supported (by design, see SUBMISSION.md): embedded options (put/call), long first coupons, floating coupons,
  ex-coupon periods. The sample holiday calendar is illustrative; load the official list in production.
