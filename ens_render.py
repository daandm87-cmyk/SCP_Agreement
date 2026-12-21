"""
Ensemble map rendering: one PNG per day with the cross-stacked probability
(large) and each ensemble system's own probability (small panels).

Color = probability of SCP > threshold. On the combined map, opacity = how
many systems reach the "agrees" probability, using the deterministic map's
render.alpha_from_agreement() rule (< 2 systems: hidden; all: opaque).
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import render


PROB_BOUNDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0001]
PROB_COLORS = ["#c9dcef", "#8fbbe0", "#4f93cc", "#2f9e57", "#8cc63f",
               "#f2d21c", "#f39019", "#e0381f", "#a3195b"]

PROJ = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5,
                             standard_parallels=(33, 45))


def _base_map(ax, small=False):
    ax.set_extent([-122, -72, 24, 50], crs=ccrs.PlateCarree())
    lw = 0.35 if small else 0.5
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#e9e9e9", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#c8d6e5", zorder=0)
    ax.add_feature(cfeature.STATES.with_scale("50m"),
                   edgecolor="#888", linewidth=lw, zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"),
                   edgecolor="#444", linewidth=lw + 0.1, zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),
                   edgecolor="#444", linewidth=lw + 0.1, zorder=2)


def _mesh(ax, lon2d, lat2d, prob, cmap, norm, alpha=None):
    prob = np.where(np.isfinite(prob), prob, 0.0)
    hide = prob < PROB_BOUNDS[0]
    if alpha is not None:
        hide |= alpha == 0
        alpha = np.where(hide, 0.0, alpha)
    else:
        alpha = np.where(hide, 0.0, 1.0)
    ax.pcolormesh(lon2d, lat2d, prob, cmap=cmap, norm=norm,
                  transform=ccrs.PlateCarree(), shading="auto",
                  rasterized=True, zorder=3, alpha=alpha)


def render_ensemble_day(combined, n_agree, n_systems, per_system, lats, lons,
                        valid_time, day_num, scp_threshold, agree_prob,
                        out_png: Path):
    """
    per_system: {name: (prob array or None, meta dict or None)} in panel order.
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(PROB_COLORS)
    norm = BoundaryNorm(PROB_BOUNDS, ncolors=len(PROB_COLORS))
    lon2d, lat2d = np.meshgrid(lons, lats)

    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.78], wspace=0.04,
                          hspace=0.16, left=0.01, right=0.99, top=0.9, bottom=0.17)

    ax = fig.add_subplot(gs[:, :2], projection=PROJ)
    _base_map(ax)
    alpha = render.alpha_from_agreement(n_agree, n_systems)
    _mesh(ax, lon2d, lat2d, combined, cmap, norm, alpha=alpha)
    used = [n for n, (p, _) in per_system.items() if p is not None]
    total_mem = sum(m["members"] for p, m in per_system.values() if p is not None)
    ax.set_title(
        f"Ensemble SCP agreement  |  Day {day_num}  |  valid "
        f"{valid_time:%a %Y-%m-%d %HZ}\n"
        f"Mean of P(SCP > {scp_threshold:g}) over {len(used)} ensembles "
        f"({total_mem} members), each ensemble weighted equally",
        fontsize=11.5, loc="left")

    for i, (name, (prob, meta)) in enumerate(per_system.items()):
        sax = fig.add_subplot(gs[i, 2], projection=PROJ)
        _base_map(sax, small=True)
        if prob is None:
            sax.set_title(f"{name}: unavailable", fontsize=9.5, loc="left",
                          color="#a33")
            continue
        _mesh(sax, lon2d, lat2d, prob, cmap, norm)
        sax.set_title(f"{name}  {meta['members']} mem  {meta['run']} "
                      f"F{meta['fxx']:03d}", fontsize=9.5, loc="left")

    cax = fig.add_axes([0.06, 0.105, 0.55, 0.022])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(PROB_BOUNDS[:-1] + [1.0])
    cb.set_ticklabels([f"{int(round(b * 100))}%" for b in PROB_BOUNDS[:-1]] + ["100%"])
    cb.set_label(f"Probability of SCP > {scp_threshold:g} (share of members)")
    fig.text(0.06, 0.015,
             f"Large map opacity = ensembles agreeing (>= {agree_prob:.0%} of "
             f"their members): fewer than 2 hidden, all {n_systems} opaque.  "
             f"Small maps: each ensemble on its own, no opacity.",
             fontsize=8.5, color="#444")

    plt.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)
    print(f"[render] wrote {out_png}")
