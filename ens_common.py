"""
Shared helpers for the ensemble fetchers (ens_gefs, ens_geps, ens_ecmwf).

Every ensemble fetcher returns an xr.Dataset on its native CONUS subset with
dims (member, latitude, longitude) and the same variables as the
deterministic fetchers:

    mlcape, mlcin (NaN if the system has no CIN), srh_03, shear_06

plus attrs: system, run_init, forecast_hour, valid_time, n_members.
"""

import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr

import scp_math


HTTP_TIMEOUT_S = 120
USER_AGENT = "SCP_Agreement-ens/1 (python-urllib)"

# Fetch box (a bit wider than the 0.5 deg output grid, for interpolation)
CONUS_LAT = (20.0, 55.0)
CONUS_LON = (-130.0, -60.0)

PRESSURE_LEVELS = [1000, 925, 850, 700, 500]


def candidate_runs(target_valid_time, cycle_hours, lag_hours, max_fxx,
                   lookback_hours=72, step_ok=None):
    """Yield (run_init, fxx) newest-first for runs that can reach the target."""
    now = pd.Timestamp.now('UTC').tz_localize(None)
    target = pd.Timestamp(target_valid_time)
    if target.tzinfo:
        target = target.tz_localize(None)
    newest = now.floor(f"{cycle_hours}h")
    for k in range(0, lookback_hours // cycle_hours + 1):
        run_init = newest - pd.Timedelta(hours=cycle_hours * k)
        if (now - run_init).total_seconds() / 3600.0 < lag_hours:
            continue
        fxx = int((target - run_init).total_seconds() / 3600.0)
        if 0 <= fxx <= max_fxx and (step_ok is None or step_ok(fxx)):
            yield run_init, fxx


def request(url, method="GET", byte_range=None):
    headers = {"User-Agent": USER_AGENT}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    req = urllib.request.Request(url, method=method, headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} for {url.rsplit('/', 1)[-1]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"network error for {url.rsplit('/', 1)[-1]}: "
                           f"{getattr(e, 'reason', e)}") from None


def exists(url):
    try:
        with request(url, method="HEAD"):
            return True
    except RuntimeError:
        return False


def read_bytes(url, byte_range=None, retries=2):
    last = None
    for _ in range(retries + 1):
        try:
            with request(url, byte_range=byte_range) as resp:
                return resp.read()
        except RuntimeError as e:
            last = e
            if "HTTP 404" in str(e):
                break
    raise last


def subset_conus(lat, lon, arrays):
    """scp_math.subset_to_region for arrays shaped (..., lat, lon)."""
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    lon_norm = np.where(lon > 180, lon - 360, lon)
    li = np.where((lat >= CONUS_LAT[0]) & (lat <= CONUS_LAT[1]))[0]
    lo = np.where((lon_norm >= CONUS_LON[0]) & (lon_norm <= CONUS_LON[1]))[0]
    ys = slice(li[0], li[-1] + 1)
    xs = slice(lo[0], lo[-1] + 1)
    return (lat[ys], lon_norm[xs],
            {k: np.asarray(a)[..., ys, xs] for k, a in arrays.items()})


def derive_from_levels(u10, v10, u_pl, v_pl, gh_pl, surface_elev_m=100.0):
    """
    SRH/shear for every member at once, same method as the deterministic
    ECMWF/ICON/UKMO fetchers: 10 m wind prepended at surface_elev + 10 m.

    u10, v10: (member, lat, lon); u_pl, v_pl, gh_pl: (level, member, lat, lon)
    with levels ordered as PRESSURE_LEVELS.
    """
    u_aug = np.concatenate([u10[None], u_pl], axis=0)
    v_aug = np.concatenate([v10[None], v_pl], axis=0)
    gh_aug = np.concatenate(
        [np.full((1,) + u10.shape, surface_elev_m + 10.0), gh_pl], axis=0)
    pres_aug = np.concatenate([[1013.0], np.asarray(PRESSURE_LEVELS, float)])
    return scp_math.grid_derive_srh_and_shear(
        u_aug, v_aug, gh_aug, pres_aug, surface_elev_m=surface_elev_m)


def build_dataset(system, run_init, fxx, target, lat, lon,
                  cape, cin, srh, shear, notes=""):
    n_mem = cape.shape[0]
    if cin is None:
        cin = np.full(cape.shape, np.nan)
    dims = ("member", "latitude", "longitude")
    ds = xr.Dataset(
        data_vars={
            "mlcape":   (dims, np.asarray(cape, float)),
            "mlcin":    (dims, np.asarray(cin, float)),
            "srh_03":   (dims, np.asarray(srh, float)),
            "shear_06": (dims, np.asarray(shear, float)),
        },
        coords={"member": np.arange(n_mem), "latitude": np.asarray(lat, float),
                "longitude": np.asarray(lon, float)},
    )
    ds.attrs.update({
        "system": system, "run_init": str(run_init), "forecast_hour": int(fxx),
        "valid_time": str(pd.Timestamp(target)), "n_members": int(n_mem),
        "notes": notes,
    })
    return ds
