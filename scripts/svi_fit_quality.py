"""Fit the SVI surface for each quote date and save per-expiry fit quality.

Usage: python scripts/svi_fit_quality.py data results/svi_fit_quality.csv
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: svi.py, svi_data.py, black76.py
import numpy as np, pandas as pd
from svi_data import load_day, prepare_slices
from svi import fit_surface, min_g, calendar_gap

data_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(data_dir.glob("Q*/max_spx_options_filtered_*.csv")):
    t0 = time.time()
    day = load_day(f)
    slices = prepare_slices(day)
    surf = fit_surface(slices, spot=float(day["underlying_last"].iloc[0]))
    for i, fit in enumerate(surf.fits):
        rows.append(dict(
            quote_date=str(day["quote_date"].iloc[0]), expiry=fit.data.expiry,
            dte=round(fit.data.T * 365, 2), n_quotes=len(fit.data.k),
            rmse_vol_pts=fit.rmse_vol_points, share_inside_bid_ask=fit.share_inside_bid_ask,
            min_g=min_g(fit), calendar_gap=calendar_gap(surf.fits[i - 1], fit) if i else np.nan,
            penalty=fit.penalty, status=fit.status))
    print(f.name, len(surf.fits), "slices", round(time.time() - t0, 1), "s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
