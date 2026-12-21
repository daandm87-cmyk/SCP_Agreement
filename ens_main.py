"""
SCP_Agreement ensemble version: cross-stacked ensemble SCP probabilities.

For each day (00Z valid time, Day 1-15 by default):
    1. Fetch ECMWF ENS (50), GEFS (31) and GEPS (21) members.
    2. Regrid each system's members to a common 0.5 deg CONUS grid.
    3. Per member: fixed-layer SCP (scp_math.compute_scp_fixed, same as the
       deterministic map).
    4. Per system: P = share of members with SCP > SCP_THRESHOLD (the same
       threshold the deterministic map counts as "agrees").
    5. Cross-stack: color = mean of the system probabilities (each system
       weighted equally, so ECMWF's 50 members can't outvote the others);
       opacity = number of systems with P >= SYSTEM_AGREE_PROB, using the
       deterministic map's agreement->opacity rule.
    6. Render one PNG (combined map + one small map per system) and a small
       JSON with the day's metadata. ens_index.py builds the slider page.

Usage:
    python ens_main.py                         # Day 1-15 from tomorrow 00Z
    python ens_main.py --day-from 4 --day-to 6 --start-date 2026-12-22
    python ens_main.py --out docs/ensemble     # output dir (default)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import scp_math
import ens_ecmwf
import ens_gefs
import ens_geps
import ens_render
import ens_index


GRID_LATS = np.arange(24.0, 50.0 + 1e-6, 0.5)
GRID_LONS = np.arange(-125.0, -65.0 + 1e-6, 0.5)

SCP_THRESHOLD = 2.0        # same as main.AGREEMENT_THRESHOLD
SYSTEM_AGREE_PROB = 0.30   # a system "agrees" when >= 30% of its members do
DEFAULT_DAYS = 15

SYSTEMS = [
    ("ECMWF-ENS", ens_ecmwf.fetch_ecmwf_ens),
    ("GEFS",      ens_gefs.fetch_gefs),
    ("GEPS",      ens_geps.fetch_geps),
]


def regrid(ds: xr.Dataset) -> xr.Dataset:
    lon = ds["longitude"].values
    ds = ds.assign_coords(longitude=np.where(lon > 180, lon - 360, lon))
    ds = ds.sortby("longitude").sortby("latitude")
    return ds.interp(latitude=GRID_LATS, longitude=GRID_LONS, method="linear")


def member_probability(ds: xr.Dataset) -> np.ndarray:
    """Share of members with SCP_fixed > SCP_THRESHOLD (NaN members ignored)."""
    scp = scp_math.compute_scp_fixed(ds["mlcape"].values, ds["srh_03"].values,
                                     ds["shear_06"].values)
    valid = np.isfinite(scp)
    n_valid = valid.sum(axis=0)
    hits = (np.where(valid, scp, -np.inf) > SCP_THRESHOLD).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_valid > 0, hits / n_valid, np.nan)


def process_day(day_num, target, out_dir: Path):
    print(f"\n=== Ensemble Day {day_num} | valid {target} ===")
    probs, meta, failed = {}, {}, []
    for name, fetch in SYSTEMS:
        t0 = time.time()
        try:
            ds = fetch(target)
        except Exception as e:
            print(f"[WARN] {name} failed for {target}: {e}")
            failed.append(name)
            continue
        probs[name] = member_probability(regrid(ds))
        meta[name] = {"run": f"{pd.Timestamp(ds.attrs['run_init']):%d/%HZ}",
                      "fxx": ds.attrs["forecast_hour"],
                      "members": ds.attrs["n_members"]}
        print(f"[{name}] max P(SCP>{SCP_THRESHOLD:g}) = "
              f"{np.nanmax(probs[name]):.0%}  ({time.time() - t0:.0f}s)")

    if not probs:
        print(f"[ERROR] Ensemble Day {day_num}: no system succeeded, skipping")
        return None

    stack = np.stack(list(probs.values()))
    combined = np.nanmean(stack, axis=0)
    n_agree = (np.nan_to_num(stack) >= SYSTEM_AGREE_PROB).sum(axis=0)
    print(f"[Ensemble Day {day_num}] systems: {list(probs)}  "
          f"max combined P = {np.nanmax(combined):.0%}")

    png = f"ens_day{day_num:02d}.png"
    ens_render.render_ensemble_day(
        combined, n_agree, len(probs),
        {name: (probs.get(name), meta.get(name)) for name, _ in SYSTEMS},
        GRID_LATS, GRID_LONS, target, day_num,
        SCP_THRESHOLD, SYSTEM_AGREE_PROB, out_dir / png)

    info = {"day": day_num, "valid": str(target), "png": png,
            "systems": meta, "failed": failed}
    (out_dir / f"ens_day{day_num:02d}.json").write_text(json.dumps(info))
    return info


def default_start():
    now = pd.Timestamp.now('UTC').tz_localize(None)
    return (now + pd.Timedelta(days=1)).normalize()


def parse_args():
    p = argparse.ArgumentParser(description="SCP_Agreement ensemble version")
    p.add_argument("--days", type=int, default=DEFAULT_DAYS)
    p.add_argument("--day-from", type=int, default=1)
    p.add_argument("--day-to", type=int, default=None)
    p.add_argument("--start-date", default=None,
                   help="Day 1 date (YYYY-MM-DD), 00Z. Default: tomorrow 00Z.")
    p.add_argument("--out", default="docs/ensemble")
    p.add_argument("--no-index", action="store_true",
                   help="skip building index.html (parallel shard jobs)")
    return p.parse_args()


def main():
    args = parse_args()
    start = (pd.Timestamp(args.start_date).normalize() if args.start_date
             else default_start())
    day_to = args.day_to or args.days
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== SCP_Agreement ensemble: Day {args.day_from}-{day_to} "
          f"from {start:%Y-%m-%d} 00Z -> {out_dir} ===")

    done = 0
    for d in range(args.day_from, day_to + 1):
        if process_day(d, start + pd.Timedelta(days=d - 1), out_dir):
            done += 1
    if done == 0:
        raise RuntimeError("No ensemble days were rendered")
    if not args.no_index:
        ens_index.build_index(out_dir)
    print(f"\n=== done: {done} ensemble days rendered ===")


if __name__ == "__main__":
    main()
