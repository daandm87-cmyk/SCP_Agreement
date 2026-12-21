"""
ECMWF ENS fetcher (ECMWF Open Data, via the ecmwf-opendata client).
Verified 2026-12-21.

    https://data.ecmwf.int/forecasts/{YYYYMMDD}/{HH}z/ifs/0p25/enfo/
        {YYYYMMDDHH}0000-{step}h-enfo-ef.index / .grib2

    50 perturbed members (type=pf, number 1..50), 0.25 deg global.
    00/12Z runs reach 360 h (3-hourly to 144, then 6-hourly).

Fields per member (18 messages, ~0.3-1 MB each, so ~0.5 GB per valid time):
    sfc: mucape, 10u, 10v      pl: u, v, gh at 1000/925/850/700/500
No CIN in open data (mlcin = NaN), as in the deterministic ECMWF fetcher.

Files are opened lazily and only the CONUS box of each message is read, so
the 50 global members never sit in memory at once.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import cfgrib
from ecmwf.opendata import Client

import ens_common as ec


INDEX_BASE = "https://data.ecmwf.int/forecasts"
MAX_FXX = 360
LAG_HOURS = 8
MEMBERS = list(range(1, 51))
# data.ecmwf.int answers 900 range requests per valid time with HTTP 429
# (tested 2026-12-21), so use ECMWF's cloud mirrors first. The AWS mirror
# returned 503 from the test machine. Retries are capped: the client's
# default (500 retries x 120 s) looks like a hang.
SOURCES = ("google", "azure", "ecmwf")
CLIENT_KW = dict(maximum_retries=3, retry_after=15)


def _step_ok(fxx):
    return fxx % 3 == 0 if fxx <= 144 else fxx % 6 == 0


def _index_url(run_init, step):
    hh = f"{run_init.hour:02d}"
    return (f"{INDEX_BASE}/{run_init:%Y%m%d}/{hh}z/ifs/0p25/enfo/"
            f"{run_init:%Y%m%d}{hh}0000-{step}h-enfo-ef.index")


def _retrieve(target, **req):
    last = None
    for src in SOURCES:
        try:
            Client(source=src, **CLIENT_KW).retrieve(target=str(target), **req)
            return
        except Exception as e:      # client raises various types
            last = e
            print(f"[ECMWF-ENS] source '{src}' failed: {str(e)[:120]}")
    raise RuntimeError(f"ECMWF ENS download failed: {last}")


def _conus_slices(lat, lon):
    lon_n = np.where(lon > 180, lon - 360, lon)
    li = np.where((lat >= ec.CONUS_LAT[0]) & (lat <= ec.CONUS_LAT[1]))[0]
    lo = np.where((lon_n >= ec.CONUS_LON[0]) & (lon_n <= ec.CONUS_LON[1]))[0]
    return slice(li[0], li[-1] + 1), slice(lo[0], lo[-1] + 1), lon_n


def _var(datasets, names):
    for ds in datasets:
        for n in names:
            if n in ds.data_vars:
                return ds, ds[n]
    raise RuntimeError(f"ECMWF ENS: none of {names} in GRIB")


def fetch_ecmwf_ens(target_valid_time):
    target = pd.Timestamp(target_valid_time)
    candidates = list(ec.candidate_runs(target, 12, LAG_HOURS, MAX_FXX,
                                        step_ok=_step_ok))
    if not candidates:
        raise RuntimeError(f"no ECMWF ENS run within F000-F{MAX_FXX} of {target}")
    chosen = next(((r, s) for r, s in candidates if ec.exists(_index_url(r, s))), None)
    if chosen is None:
        tried = ", ".join(f"{r:%d/%HZ}" for r, _ in candidates)
        raise RuntimeError(f"no ECMWF ENS run had data for {target} (tried {tried})")
    run_init, step = chosen
    common = dict(date=run_init.strftime("%Y%m%d"), time=run_init.hour,
                  step=step, stream="enfo", type="pf", number=MEMBERS)

    with tempfile.TemporaryDirectory(prefix="ecens_") as td:
        tmp = Path(td)
        sfc, pl = tmp / "sfc.grib2", tmp / "pl.grib2"
        _retrieve(sfc, levtype="sfc", param=["mucape", "10u", "10v"], **common)
        _retrieve(pl, levtype="pl", levelist=ec.PRESSURE_LEVELS,
                  param=["u", "v", "gh"], **common)
        mb = (sfc.stat().st_size + pl.stat().st_size) / 2**20

        kw = {"indexpath": ""}
        sfc_ds = cfgrib.open_datasets(str(sfc), backend_kwargs=kw)
        pl_ds = cfgrib.open_datasets(str(pl), backend_kwargs=kw)
        ds0, cape = _var(sfc_ds, ["mucape", "cape"])
        lat_all, lon_all = ds0["latitude"].values, ds0["longitude"].values
        ys, xs, lon_n = _conus_slices(lat_all, lon_all)

        def read(da):
            # (number, [isobaricInhPa,] lat, lon) -> lazily slice to CONUS
            arr = da.isel(latitude=ys, longitude=xs).values.astype(float)
            nums = np.atleast_1d(da["number"].values)
            if len(nums) != len(MEMBERS):
                raise RuntimeError(f"ECMWF ENS {da.name}: {len(nums)} members")
            return arr

        cape_a = read(cape)
        u10 = read(_var(sfc_ds, ["u10", "10u"])[1])
        v10 = read(_var(sfc_ds, ["v10", "10v"])[1])
        pl0, u_da = _var(pl_ds, ["u"])
        pres = pl0["isobaricInhPa"].values
        order = [int(np.where(pres == p)[0][0]) for p in ec.PRESSURE_LEVELS]
        # (number, level, lat, lon) -> (level, number, lat, lon), PRESSURE_LEVELS order
        u_pl = np.moveaxis(read(u_da), 1, 0)[order]
        v_pl = np.moveaxis(read(_var(pl_ds, ["v"])[1]), 1, 0)[order]
        gh_pl = np.moveaxis(read(_var(pl_ds, ["gh"])[1]), 1, 0)[order]
        lat, lon = lat_all[ys], lon_n[xs]
        del sfc_ds, pl_ds

    srh, shear = ec.derive_from_levels(u10, v10, u_pl, v_pl, gh_pl)
    print(f"[ECMWF-ENS] run={run_init} F{step:03d} {len(MEMBERS)} members "
          f"-> {cape_a.shape[1:]} grid ({mb:.0f} MB downloaded)")
    return ec.build_dataset(
        "ECMWF-ENS", run_init, step, target, lat, lon,
        cape_a, None, srh, shear,
        notes="MUCAPE; SRH/shear derived from pressure-level winds + "
              "geopotential height. No CIN in open data.")
