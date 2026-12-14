"""
Option-implied rates from SPX put-call parity, benchmarked against a SOFR curve
built from CME SR1 futures settlements.

For each quote date and each expiry:
    C - P = D*F - D*K          (European options, D = discount factor, F = forward)
A weighted regression of (C - P) on K over near-the-money strikes gives
    slope = -D,  intercept = D*F
so
    r = -ln(D) / T             (continuous, ACT/365)
    se(r) = se(slope) / (D*T)
    q = r - ln(F/S) / T        (implied dividend yield)

Each point is weighted by 1 / (spread_call^2 + spread_put^2), so wide,
stale quotes count for little.

SOFR benchmark: each outright SR1 contract settles to the average SOFR over its
calendar month (simple, ACT/360). The growth factor from the quote date to the
expiry compounds those monthly rates day by day; it is then converted to a
continuous ACT/365 rate so it is on the same basis as r. For the current month
the contract's full-month average stands in for the remaining days (an
approximation; the error is small except in months with a Fed move).

Usage:
    python parity_rates.py --data-dir data --glbx-dir GLBX-... --out-dir results/rates
"""

import argparse
import io
import re
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import zstandard

SR1_OUTRIGHT = re.compile(r"^SR1([FGHJKMNQUVXZ])(\d)$")
MONTH_CODES = "FGHJKMNQUVXZ"
STAT_SETTLEMENT = 3

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


# ---------------------------------------------------------------- SOFR curve
def load_sr1_settlements(glbx_dir: Path, trade_day: date) -> dict[date, float]:
    """Return {first day of contract month: settlement rate (decimal)} for one trade date."""
    path = glbx_dir / f"glbx-mdp3-{trade_day:%Y%m%d}.statistics.csv.zst"
    with open(path, "rb") as f:
        text = zstandard.ZstdDecompressor().stream_reader(f).read().decode()
    stats = pd.read_csv(io.StringIO(text))
    stats = stats[(stats["stat_type"] == STAT_SETTLEMENT) & stats["symbol"].str.match(SR1_OUTRIGHT)]
    stats = stats[pd.to_datetime(stats["ts_ref"]).dt.date == trade_day]
    # Keep the last published settlement per contract (final supersedes preliminary).
    latest = stats.sort_values("ts_recv").drop_duplicates("symbol", keep="last")

    curve = {}
    for symbol, price in zip(latest["symbol"], latest["price"]):
        code, digit = SR1_OUTRIGHT.match(symbol).groups()
        year = 2020 + int(digit)
        if year < trade_day.year - 1:  # one-digit years wrap each decade
            year += 10
        curve[date(year, MONTH_CODES.index(code) + 1, 1)] = (100.0 - price) / 100.0
    return dict(sorted(curve.items()))


def sofr_zero_rate(curve: dict[date, float], start: date, end: date) -> float:
    """Continuous ACT/365 rate from start to end, compounding SR1 monthly averages daily."""
    log_growth, day = 0.0, start
    while day < end:
        month = date(day.year, day.month, 1)
        if month not in curve:
            return np.nan
        log_growth += np.log1p(curve[month] / 360.0)
        day += timedelta(days=1)
    return log_growth / ((end - start).days / 365.0)


# ---------------------------------------------------------- parity regression
def parity_pairs(chain: pd.DataFrame) -> pd.DataFrame:
    calls = chain[chain["option_type"] == "call"]
    puts = chain[chain["option_type"] == "put"]
    pairs = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    for leg in ("c", "p"):
        pairs[f"mid_{leg}"] = (pairs[f"bid_{leg}"] + pairs[f"ask_{leg}"]) / 2
        pairs[f"spread_{leg}"] = pairs[f"ask_{leg}"] - pairs[f"bid_{leg}"]
    pairs["c_minus_p"] = pairs["mid_c"] - pairs["mid_p"]
    return pairs


def fit_expiry(chain: pd.DataFrame, spot: float, args) -> dict | None:
    T = float(chain["dte"].iloc[0]) / 365.0
    pairs = parity_pairs(chain)
    ok = (
        (pairs["bid_c"] > 0)
        & (pairs["bid_p"] > 0)
        & (pairs["spread_c"] / pairs["mid_c"] <= args.max_rel_spread)
        & (pairs["spread_p"] / pairs["mid_p"] <= args.max_rel_spread)
        & ((pairs["strike"] / spot - 1).abs() <= args.band)
    )
    pairs = pairs[ok]
    if len(pairs) < args.min_pairs:
        return None

    weights = 1.0 / (pairs["spread_c"] ** 2 + pairs["spread_p"] ** 2)
    model = sm.WLS(pairs["c_minus_p"], sm.add_constant(pairs["strike"]), weights=weights).fit(cov_type="HC1")
    slope, intercept = model.params["strike"], model.params["const"]
    se_slope = model.bse["strike"]
    D = -slope
    if D <= 0:
        return None
    F = intercept / D
    r = -np.log(D) / T
    return dict(
        dte=float(chain["dte"].iloc[0]),
        T=T,
        n_pairs=len(pairs),
        discount_factor=D,
        forward=F,
        r_pct=100 * r,
        se_r_bp=1e4 * se_slope / (D * T),
        div_yield_pct=100 * (r - np.log(F / spot) / T),
        resid_bp_of_spot=1e4 * np.sqrt(np.average(model.resid**2, weights=weights)) / spot,
    )


def naive_single_expiry(chain: pd.DataFrame) -> float:
    """The original notebook's method (unweighted OLS, every strike) for comparison."""
    pairs = parity_pairs(chain)
    T = float(chain["dte"].iloc[0]) / 365.0
    slope = np.polyfit(pairs["strike"], pairs["c_minus_p"], 1)[0]
    return 100 * -np.log(-slope) / T


# ---------------------------------------------------------------------- plots
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_term_structures(res: pd.DataFrame, out: Path):
    dates = sorted(res["quote_date"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for ax, qd in zip(axes.flat, dates):
        d = res[res["quote_date"] == qd].sort_values("dte")
        ax.plot(d["dte"], d["sofr_pct"], color=ORANGE, linewidth=2, label="SOFR curve (CME SR1)")
        ax.errorbar(
            d["dte"], d["r_pct"], yerr=1.96 * d["se_r_bp"] / 100, fmt="o", color=BLUE,
            markersize=4.5, elinewidth=1.2, capsize=0, label="SPX parity-implied rate (95% CI)",
        )
        ax.set_title(qd, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Days to expiry", color=INK_2, fontsize=9)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rate (%, continuous)", color=INK_2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Option-implied financing rate vs SOFR, expiries of 90+ days", x=0.01, ha="left",
                 y=0.995, fontsize=13, color=INK)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_spread(res: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.errorbar(
        res["dte"], res["spread_bp"], yerr=1.96 * res["se_r_bp"], fmt="o", color=BLUE,
        markersize=4.5, elinewidth=1.0, capsize=0,
    )
    ax.set_xlabel("Days to expiry", color=INK_2, fontsize=9)
    ax.set_ylabel("Implied rate minus SOFR (bp)", color=INK_2, fontsize=9)
    ax.set_title(
        "SPX box-implied spread over SOFR, expiries of 90+ days, four quote dates (95% CI)",
        color=INK, fontsize=12, loc="left",
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="repo data/ folder (Q1..Q4 CSVs)")
    p.add_argument("--glbx-dir", type=Path, required=True, help="Databento SR1 statistics folder")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-dte", type=float, default=30, help="expiries kept in the per-expiry table")
    p.add_argument("--summary-min-dte", type=float, default=90,
                   help="expiries used for the summary and plots; below ~90 days se(r) is too wide")
    p.add_argument("--band", type=float, default=0.10, help="max |K/S - 1| used in the regression")
    p.add_argument("--max-rel-spread", type=float, default=0.25, help="max (ask-bid)/mid per leg")
    p.add_argument("--min-pairs", type=int, default=10)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, naive = [], []
    for path in sorted(args.data_dir.glob("Q*/max_spx_options_filtered_*.csv")):
        day = pd.read_csv(path)
        quote_day = date.fromisoformat(str(day["quote_date"].iloc[0]))
        spot = float(day["underlying_last"].iloc[0])
        curve = load_sr1_settlements(args.glbx_dir, quote_day)
        for expiry, chain in day.groupby("expire_date"):
            if expiry == "2023-11-17":
                naive.append(dict(quote_date=str(quote_day), dte=float(chain["dte"].iloc[0]),
                                  original_method_r_pct=naive_single_expiry(chain)))
            if chain["dte"].iloc[0] < args.min_dte:
                continue
            fit = fit_expiry(chain, spot, args)
            if fit is None:
                continue
            sofr = sofr_zero_rate(curve, quote_day, date.fromisoformat(expiry))
            rows.append(dict(quote_date=str(quote_day), expiry=expiry, spot=spot, **fit,
                             sofr_pct=100 * sofr))

    res = pd.DataFrame(rows)
    res["spread_bp"] = 100 * (res["r_pct"] - res["sofr_pct"])
    res["spread_z"] = res["spread_bp"] / res["se_r_bp"]
    res["in_summary"] = res["dte"] >= args.summary_min_dte
    res.round(6).to_csv(args.out_dir / "parity_rates_by_expiry.csv", index=False)

    buckets = pd.cut(res["dte"], [0, 60, 90, 180, 400], labels=["30-60", "60-90", "90-180", "180+"])
    precision = res.groupby(buckets, observed=True)["se_r_bp"].median().rename("median_se_r_bp")
    precision.round(1).to_csv(args.out_dir / "rate_precision_by_maturity.csv")
    full = res
    res = res[res["in_summary"]]

    # Inverse-variance weighted summary per quote date.
    def summarise(g):
        w = 1 / g["se_r_bp"] ** 2
        valid = g["sofr_pct"].notna()
        return pd.Series(dict(
            expiries=len(g),
            dte_range=f"{g['dte'].min():.0f}-{g['dte'].max():.0f}",
            median_se_r_bp=g["se_r_bp"].median(),
            weighted_spread_bp=np.average(g.loc[valid, "spread_bp"], weights=w[valid]),
            spread_bp_min=g["spread_bp"].min(),
            spread_bp_max=g["spread_bp"].max(),
            median_div_yield_pct=g["div_yield_pct"].median(),
        ))

    summary = res.groupby("quote_date").apply(summarise, include_groups=False).reset_index()
    summary.round(3).to_csv(args.out_dir / "parity_rates_summary.csv", index=False)

    naive = pd.DataFrame(naive).merge(
        full[full["expiry"] == "2023-11-17"][["quote_date", "r_pct", "se_r_bp", "sofr_pct"]],
        on="quote_date", how="left")
    naive.round(4).to_csv(args.out_dir / "nov17_original_vs_revised.csv", index=False)

    plot_term_structures(res, args.out_dir / "implied_rate_vs_sofr.png")
    plot_spread(res, args.out_dir / "spread_over_sofr.png")

    pd.set_option("display.width", 200)
    print(precision.round(1).to_string())
    print()
    print(summary.round(2).to_string(index=False))
    print()
    print(naive.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
