# Implied Volatility Surface from SPX Options

> **Team project**, NC State University, Master of Financial Mathematics (Sep–Dec 2026).
> Ryan Avallone, Maxwell Cheng, Venkata Bharghava Dhumale, Gavin Reider, Fauzaan Shareef, Yikun Song. Lead: Shreyansh Sharma. Advisors: Dr. Tao Pang, Mr. Patrick Roberts.
> Original repository: [ravs0518/Implied-Volatility-Surface-from-SPX-Options](https://github.com/ravs0518/Implied-Volatility-Surface-from-SPX-Options). Commit history is preserved, so each contribution keeps its author.
>
> **My focus (Bharghav Dhumale):** option-implied interest rates from put-call parity, benchmarking against a SOFR curve from CME SR1 futures, and implied forwards and dividend yields. I also co-developed the implied-volatility solver and SVI calibration with the team. See [Results](#results).

## Overview

This project builds a continuous, arbitrage-free implied volatility surface from discrete S&P 500 index (SPX) option quotes on four trading days in 2023.

1. **Rates.** Back out discount factors, forwards and dividend yields from put-call parity, and compare the option-implied rate with SOFR.
2. **Implied volatility.** Invert the Black-76 model on forward prices with Newton-Raphson and a Brent fallback (bisection as the baseline).
3. **SVI surface.** Fit raw SVI smiles to each expiry, with penalties against butterfly and calendar arbitrage, and interpolate total variance across maturities.

## Data

The raw data is **not included** in this repository, because the vendors' licences don't allow redistribution. To reproduce the results:

- **SPX options:** end-of-day quotes from [OptionsDX](https://www.optionsdx.com). The analysis reads four single-day files, `data/Q1/ … data/Q4/max_spx_options_filtered_<date>.csv`, for 2023-01-04, 2023-06-30, 2023-08-15 and 2023-11-14, filtered as below. These were prepared during the project; no script in this repository regenerates them. `scripts/clean_optionsdx.py` produces the full-year cleaned file.
- **CME SR1 (1-month SOFR) futures:** daily settlement statistics from [Databento](https://databento.com), dataset `GLBX.MDP3`, schema `statistics`, saved as `glbx-mdp3-YYYYMMDD.statistics.csv.zst` in one folder.

Filters used in the main analysis: positive bid, implied volatility of 100% or less, strike/spot between 0.75 and 1.25, and 365 days to expiry or fewer.

| Quarter | Date | Observations |
|---|---|---:|
| Q1 | January 4, 2023 | 9,940 |
| Q2 | June 30, 2023 | 10,272 |
| Q3 | August 15, 2023 | 10,104 |
| Q4 | November 14, 2023 | 10,387 |
| **Total** | | **40,703** |

## How to run

```bash
pip install -r requirements.txt

# Option-implied rates vs SOFR (writes results/rates/)
python scripts/parity_rates.py --data-dir data --glbx-dir <folder with SR1 statistics files> --out-dir results/rates

# SVI fit quality for every expiry (writes results/svi_fit_quality.csv, about 2 minutes)
python scripts/svi_fit_quality.py data results/svi_fit_quality.csv
```

## Results

### Option-implied rates vs SOFR

For each quote date and expiry, put-call parity for European SPX options gives

    C − P = D·F − D·K

where D is the discount factor and F the forward. A regression of (C − P) on strike gives slope = −D and intercept = D·F. From those:

- implied rate: r = −ln(D)/T
- standard error: se(r) = se(slope)/(D·T)
- implied dividend yield: q = r − ln(F/S)/T

The regression uses strikes within ±10% of spot where both legs have a bid-ask spread of at most 25% of mid. Each strike is weighted by 1/(spread_call² + spread_put²), and standard errors are heteroskedasticity-robust (HC1).

The benchmark compounds each SR1 contract's monthly average SOFR daily from the quote date to the expiry, converted to the same continuous ACT/365 basis.

**Short expiries can't pin down the rate.** Median standard error of r:

| Days to expiry | 30–60 | 60–90 | 90–180 | 180+ |
|---|---|---|---|---|
| Median se(r) | 61 bp | 15 bp | 7 bp | 6 bp |

The summary below uses the 57 expiries of 90 days or more (3,194 call/put pairs).

**SPX options imply a financing rate about 16 bp above SOFR.** This is the inverse-variance weighted average across those expiries. The spread is positive for 86% of them.

| Quote date | Expiries | Weighted spread over SOFR | Median implied dividend yield |
|---|---|---|---|
| 2023-01-04 | 14 | +5.4 bp | 1.77% |
| 2023-06-30 | 15 | +4.6 bp | 1.10% |
| 2023-08-15 | 14 | +27.1 bp | 1.11% |
| 2023-11-14 | 14 | +17.9 bp | 1.37% |

Put-call parity on SPX is economically a box spread, so the parity-implied rate is a box financing rate. A positive spread over SOFR is expected, not a failed validation. The estimate also absorbs:

- the SR1 approximation for the current month
- the AM vs PM settlement difference between expiries
- the small timing gap between the 16:00 option snapshot and the index level

![Implied rate vs SOFR](results/rates/implied_rate_vs_sofr.png)
![Spread over SOFR](results/rates/spread_over_sofr.png)

An earlier single-expiry version of this analysis is kept in `results/archive/`. Its −6.1% estimate at 3 days to expiry came from noise, not the market; this is why the analysis above uses longer expiries only.

### SVI fit quality

These figures cover 157 expiry slices and 20,464 out-of-the-money quotes (`results/svi_fit_quality.csv`).

- **Arbitrage checks:** every slice has a minimum Durrleman g above zero (no butterfly arbitrage), and no adjacent slices cross (no calendar arbitrage).
- **Fit by maturity:**

| Days to expiry | Median RMSE (vol points) | Median share of quotes inside bid-ask |
|---|---|---|
| ≤30 | 1.50 | 10% |
| 30–90 | 0.49 | 18% |
| 90–180 | 0.16 | 40% |
| 180+ | 0.07 | 72% |

- **Weak spots:** raw SVI fits short-dated smiles poorly. This is worst on 2023-01-04, with 3–6 vol-point errors under 30 days. Possible improvements:
  - SSVI, or a surface fitted jointly rather than one expiry at a time
  - fitting longest-dated first, so a poor short slice doesn't constrain the ones after it
  - starting each fit from the adjacent slice's solution

![SVI surface, 2023-06-30](results/svi_surface_log_moneyness_2023-06-30.png)

### Implied-volatility solver

Newton-Raphson with a Brent fallback needed a median of 4 iterations, against 26 for bisection, and ran about 3.6x faster.

## Repository structure

- **`black76.py`, `svi.py`, `svi_data.py`**: Black-76 pricing and IV inversion, SVI calibration with arbitrage checks, data preparation.
- **`scripts/`**: data cleaning, rates analysis (`parity_rates.py`), SVI fit quality (`svi_fit_quality.py`), plots.
- **`notebooks/`**: exploratory analysis, IV inversion (bisection, Newton-Brent), term-structure analysis.
- **`results/`**: tables and figures. Rates analysis in `results/rates/`.
- **`src/`**: supporting Python and R code.
- **`helpful-docs/`**: mathematical background and Black-Scholes PDE derivations.

## Tools

Python (NumPy, pandas, SciPy, statsmodels, Matplotlib), Jupyter, R.
