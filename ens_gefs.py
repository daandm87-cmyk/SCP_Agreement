"""
GEFS ensemble fetcher (NOAA, AWS Open Data). Verified 2026-12-20.

    https://noaa-gefs-pds.s3.amazonaws.com/gefs.{YYYYMMDD}/{HH}/atmos/
        pgrb2ap5/{mem}.t{HH}z.pgrb2a.0p50.f{fff}   (+ .idx)
        pgrb2bp5/{mem}.t{HH}z.pgrb2b.0p50.f{fff}   (+ .idx)

    mem = gec00 (control) + gep01..gep30 -> 31 members; 0.5 deg global;
    runs every 6 h out to 384 h (3-hourly to 240, then 6-hourly).

Fields per member, read as byte ranges from the .idx (7 messages):
    a: CAPE/CIN 180-0 mb above ground (MLCAPE/MLCIN),
       UGRD/VGRD 10 m above ground, UGRD/VGRD 500 mb
    b: HLCY 3000-0 m above ground (native 0-3 km SRH)

0-6 km shear = |V500 - V10|, the same approximation gfs_fetcher uses.
"""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cfgrib

import ens_common as ec


BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
MAX_FXX = 384
LAG_HOURS = 6

# (file, idx match string, key, cfgrib name, typeOfLevel, level)
MESSAGES = [
    ("a", ":CAPE:180-0 mb above ground:", "cape", "cape", "pressureFromGroundLayer", None),
    ("a", ":CIN:180-0 mb above ground:",  "cin",  "cin",  "pressureFromGroundLayer", None),
    ("a", ":UGRD:10 m above ground:",     "u10",  "u10",  "heightAboveGround", 10),
    ("a", ":VGRD:10 m above ground:",     "v10",  "v10",  "heightAboveGround", 10),
    ("a", ":UGRD:500 mb:",                "u500", "u",    "isobaricInhPa", 500),
    ("a", ":VGRD:500 mb:",                "v500", "v",    "isobaricInhPa", 500),
    ("b", ":HLCY:3000-0 m above ground:", "srh",  "hlcy", "heightAboveGroundLayer", None),
]


def _url(run_init, fxx, mem, ab):
    hh = f"{run_init.hour:02d}"
    return (f"{BASE}/gefs.{run_init:%Y%m%d}/{hh}/atmos/pgrb2{ab}p5/"
            f"{mem}.t{hh}z.pgrb2{ab}.0p50.f{fxx:03d}")


def _step_ok(fxx):
    return fxx % 3 == 0 if fxx <= 240 else fxx % 6 == 0


def _ranges(idx_text, wanted):
    """Byte ranges for the idx lines containing each wanted string."""
    lines = [ln for ln in idx_text.splitlines() if ln.strip()]
    offsets = [int(ln.split(":")[1]) for ln in lines]
    out = {}
    for i, ln in enumerate(lines):
        for w in wanted:
            if w in ln and w not in out:
                end = offsets[i + 1] - 1 if i + 1 < len(lines) else None
                out[w] = (offsets[i], end)
    missing = [w for w in wanted if w not in out]
    if missing:
        raise RuntimeError(f"GEFS idx missing {missing}")
    return out


def _download_member(run_init, fxx, mem, tmp_dir):
    blobs = []
    for ab in ("a", "b"):
        url = _url(run_init, fxx, mem, ab)
        wanted = [m[1] for m in MESSAGES if m[0] == ab]
        rng = _ranges(ec.read_bytes(url + ".idx").decode(), wanted)
        for w in wanted:
            blobs.append(ec.read_bytes(url, byte_range=rng[w]))
    path = tmp_dir / f"{mem}.grib2"
    path.write_bytes(b"".join(blobs))
    return path


def _decode_member(path, mem):
    datasets = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    if not isinstance(datasets, list):
        datasets = [datasets]
    fields = {}
    lat = lon = None
    for _, _, key, name, tol, lev in MESSAGES:
        for ds in datasets:
            if name not in ds.data_vars:
                continue
            da = ds[name]
            if da.attrs.get("GRIB_typeOfLevel") != tol:
                continue
            if lev is not None and float(ds.coords[tol].values) != lev:
                continue
            fields[key] = da.values.astype(float)
            lat, lon = ds["latitude"].values, ds["longitude"].values
            break
    missing = [m[2] for m in MESSAGES if m[2] not in fields]
    if missing:
        raise RuntimeError(f"GEFS {mem}: could not decode {missing}")
    path.unlink()
    return lat, lon, fields


def fetch_gefs(target_valid_time):
    target = pd.Timestamp(target_valid_time)
    candidates = list(ec.candidate_runs(target, 6, LAG_HOURS, MAX_FXX,
                                        step_ok=_step_ok))
    if not candidates:
        raise RuntimeError(f"no GEFS run within F000-F{MAX_FXX} of {target}")
    chosen = None
    for run_init, fxx in candidates:
        # last member's b-file is about the last thing written for that hour
        if ec.exists(_url(run_init, fxx, MEMBERS[-1], "b") + ".idx"):
            chosen = (run_init, fxx)
            break
    if chosen is None:
        tried = ", ".join(f"{r:%d/%HZ}" for r, _ in candidates)
        raise RuntimeError(f"no GEFS run complete for {target} (tried {tried})")
    run_init, fxx = chosen

    with tempfile.TemporaryDirectory(prefix="gefs_") as td:
        tmp = Path(td)
        # download in parallel; decode serially (ecCodes is not thread-safe)
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(
                lambda m: _download_member(run_init, fxx, m, tmp), MEMBERS))
        results = [_decode_member(p, m) for p, m in zip(paths, MEMBERS)]

    lat, lon = results[0][0], results[0][1]
    stack = {k: np.stack([r[2][k] for r in results]) for k in results[0][2]}
    lat, lon, sub = ec.subset_conus(lat, lon, stack)
    shear = np.sqrt((sub["u500"] - sub["u10"]) ** 2
                    + (sub["v500"] - sub["v10"]) ** 2)
    print(f"[GEFS] run={run_init} F{fxx:03d} {len(MEMBERS)} members "
          f"-> {sub['cape'].shape[1:]} grid")
    return ec.build_dataset(
        "GEFS", run_init, fxx, target, lat, lon,
        sub["cape"], sub["cin"], sub["srh"], shear,
        notes="MLCAPE/MLCIN 180-0 mb, native HLCY 0-3 km, shear |V500-V10|.")
