"""
GEPS ensemble fetcher (ECCC/MSC Datamart). Verified 2026-12-21.

    https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/ensemble/geps/grib2/raw/{HH}/{hhh}/
        CMC_geps-raw_{VAR}_{LVL}_latlon0p5x0p5_{YYYYMMDDHH}_P{hhh}_allmbrs.grib2

    00/12Z runs; hhh 3-hourly to 192, then 6-hourly to 384. Each file holds
    all 21 members (control + 20 perturbed), global 0.5 deg, lat ascending,
    lon 0..359.5. cfgrib splits a file into 2 datasets (cf, pf).

Fields (19 files per valid time, ~1.5-4.5 MB each):
    CAPE_SFC_0, CIN_SFC_0 (surface-based; cfgrib 'cape'/'cin', no missing
    bitmap, unlike deterministic GDPS), UGRD/VGRD_TGL_10m,
    UGRD/VGRD/HGT_ISBL_{1000,0925,0850,0700,0500}

SRH/shear derived from pressure-level winds and real geopotential height
(GEPS publishes HGT; the deterministic CMC fetcher uses ISA heights).
"""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cfgrib

import ens_common as ec


HOSTS = ("https://dd.weather.gc.ca", "https://dd.meteo.gc.ca",
         "https://dd2.weather.gc.ca")
MAX_FXX = 384
LAG_HOURS = 6
N_MEMBERS = 21

# key -> (VAR_LVL token, cfgrib name)
FIELDS = {
    "cape": ("CAPE_SFC_0", "cape"),
    "cin":  ("CIN_SFC_0", "cin"),
    "u10":  ("UGRD_TGL_10m", "u10"),
    "v10":  ("VGRD_TGL_10m", "v10"),
}
for _p in ec.PRESSURE_LEVELS:
    FIELDS[f"u{_p}"] = (f"UGRD_ISBL_{_p:04d}", "u")
    FIELDS[f"v{_p}"] = (f"VGRD_ISBL_{_p:04d}", "v")
    FIELDS[f"z{_p}"] = (f"HGT_ISBL_{_p:04d}", "gh")


def _step_ok(fxx):
    return fxx % 3 == 0 if fxx <= 192 else fxx % 6 == 0


def _url(host, run_init, fxx, token):
    hh = f"{run_init.hour:02d}"
    return (f"{host}/{run_init:%Y%m%d}/WXO-DD/ensemble/geps/grib2/raw/{hh}/"
            f"{fxx:03d}/CMC_geps-raw_{token}_latlon0p5x0p5_"
            f"{run_init:%Y%m%d}{hh}_P{fxx:03d}_allmbrs.grib2")


def _read_members(path, name):
    """Return (lat, lon, array[21, lat, lon]) with control first."""
    dss = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    if not isinstance(dss, list):
        dss = [dss]
    parts = []
    for ds in dss:
        if name not in ds.data_vars:
            continue
        a = ds[name].values.astype(float)
        nums = np.atleast_1d(ds["number"].values) if "number" in ds.coords else np.array([0])
        if a.ndim == 2:
            a = a[None]
        parts.extend(zip(nums.tolist(), a))
    if len(parts) != N_MEMBERS:
        raise RuntimeError(f"GEPS {path.name}: {len(parts)} members of "
                           f"'{name}', expected {N_MEMBERS}")
    parts.sort(key=lambda t: t[0])
    return dss[0]["latitude"].values, dss[0]["longitude"].values, np.stack([p[1] for p in parts])


def fetch_geps(target_valid_time):
    target = pd.Timestamp(target_valid_time)
    candidates = list(ec.candidate_runs(target, 12, LAG_HOURS, MAX_FXX,
                                        step_ok=_step_ok))
    if not candidates:
        raise RuntimeError(f"no GEPS run within F000-F{MAX_FXX} of {target}")
    chosen = None
    last_token = FIELDS[f"z{ec.PRESSURE_LEVELS[-1]}"][0]
    for run_init, fxx in candidates:
        for host in HOSTS:
            if ec.exists(_url(host, run_init, fxx, last_token)):
                chosen = (run_init, fxx, host)
                break
        if chosen:
            break
    if chosen is None:
        tried = ", ".join(f"{r:%d/%HZ}" for r, _ in candidates)
        raise RuntimeError(f"no GEPS run had data for {target} "
                           f"(tried {tried} on {len(HOSTS)} hosts)")
    run_init, fxx, host = chosen

    def download(key):
        path = tmp / f"{key}.grib2"
        path.write_bytes(ec.read_bytes(_url(host, run_init, fxx, FIELDS[key][0])))
        return path

    with tempfile.TemporaryDirectory(prefix="geps_") as td:
        tmp = Path(td)
        # download in parallel; decode serially (ecCodes is not thread-safe)
        with ThreadPoolExecutor(max_workers=6) as pool:
            paths = dict(zip(FIELDS, pool.map(download, FIELDS)))
        got = []
        for key, (_, name) in FIELDS.items():
            lat, lon, arr = _read_members(paths[key], name)
            got.append((key, lat, lon, arr))
            paths[key].unlink()

    lat, lon = got[0][1], got[0][2]
    lat, lon, f = ec.subset_conus(lat, lon, {k: a for k, _, _, a in got})
    u_pl = np.stack([f[f"u{p}"] for p in ec.PRESSURE_LEVELS])
    v_pl = np.stack([f[f"v{p}"] for p in ec.PRESSURE_LEVELS])
    gh_pl = np.stack([f[f"z{p}"] for p in ec.PRESSURE_LEVELS])
    srh, shear = ec.derive_from_levels(f["u10"], f["v10"], u_pl, v_pl, gh_pl)
    print(f"[GEPS] run={run_init} F{fxx:03d} {N_MEMBERS} members "
          f"-> {f['cape'].shape[1:]} grid ({host})")
    return ec.build_dataset(
        "GEPS", run_init, fxx, target, lat, lon,
        f["cape"], f["cin"], srh, shear,
        notes="Surface-based CAPE/CIN; SRH/shear derived from pressure-level "
              "winds + geopotential height.")
