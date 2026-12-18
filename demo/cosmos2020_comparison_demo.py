import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CATALOG_PATH = "path_to_COSMOS2020_CLASSIC_R1_v2.2_p3.fits"
SPECZ_PATH   = "path_to_cosmos_specz.fits"

OUT_PATH     = "hare_cosmos2020_comparison.png"

# EAzY photo-z column (already in the catalog)
EAZY_COL     = "ez_z_phot"
Z_LO, Z_HI  = 0.01, 6.0        # spec-z range to keep
MIN_CONF     = 97               # minimum Confidence_level in spec-z file

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
for _p in (_root, _here):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hare

print(f"Reading spec-z file: {SPECZ_PATH} ...")
from astropy.io import fits as _fits
with _fits.open(SPECZ_PATH, memmap=True) as _h:
    _d    = _h[1].data
    _ids  = np.asarray(_d["Id_COS20_Classic"], np.int64)
    _zs   = np.asarray(_d["specz"],            np.float64)
    _conf = np.asarray(_d["Confidence_level"],  np.int64)
_ok = (_zs > Z_LO) & (_zs < Z_HI) & (_conf >= MIN_CONF) & (_ids > 0)
specz_map = {int(i): float(z) for i, z in zip(_ids[_ok], _zs[_ok])}
print(f"  {len(specz_map):,} secure spec-z  (confidence >= {MIN_CONF})")

print(f"\nReading catalog: {CATALOG_PATH} ...")
F, E, mask, table = hare.load_catalog(CATALOG_PATH, "cosmos2020")
print(f"  {len(table):,} total sources")

ids       = np.asarray(table["ID"], np.int64)
z_spec_all = np.array([specz_map.get(int(i), np.nan) for i in ids])
sel = np.isfinite(z_spec_all) & (mask.sum(1) >= 3)
print(f"  {sel.sum():,} sources with secure spec-z and ≥3 bands detected")

F_s    = F[sel];    E_s = E[sel];    mask_s = mask[sel]
z_spec = z_spec_all[sel]
z_eazy = np.asarray(table[EAZY_COL], float)[sel]

print("\nLoading HARE cosmos2020 ...")
model  = hare.load("cosmos2020")

print(f"Predicting on {sel.sum():,} spec-z sources ...")
z_hare = model.predict(F_s, E_s, mask_s)
print(f"  {np.isfinite(z_hare).sum():,}/{len(z_hare):,} finite predictions")

def metrics_str(z_pred, z_true):
    ok   = np.isfinite(z_pred) & np.isfinite(z_true) & (z_pred > 0)
    if ok.sum() < 10:
        return f"N={ok.sum()}"
    dz   = (z_pred[ok] - z_true[ok]) / (1 + z_true[ok])
    nmad = 1.4826 * np.median(np.abs(dz - np.median(dz)))
    eta  = np.mean(np.abs(dz) > 0.15)
    return f"N={ok.sum():,}\nNMAD={nmad:.3f}\nη={eta:.1%}"


def scatter_ax(ax, z_a, z_b, xlabel, ylabel, label=None, zmax=6.0):
    ok  = np.isfinite(z_a) & np.isfinite(z_b) & (z_a > 0) & (z_b > 0)
    za, zb = z_a[ok], z_b[ok]
    dz  = (zb - za) / (1 + za)
    out = np.abs(dz) > 0.15
    ax.scatter(za[~out], zb[~out], s=1.5, c="#aaaaaa",
               linewidths=0, rasterized=True, alpha=0.30, zorder=2)
    ax.scatter(za[out],  zb[out],  s=4.0,  c="#c0392b",
               linewidths=0, rasterized=True, alpha=0.60, zorder=3)
    zl = np.array([0, zmax])
    ax.plot(zl, zl, "k-", lw=0.9)
    ax.plot(zl, zl * 1.15 + 0.15, "k--", lw=0.4, alpha=0.4)
    ax.plot(zl, zl * 0.85 - 0.15, "k--", lw=0.4, alpha=0.4)
    ax.set_xlim(0, zmax); ax.set_ylim(0, zmax)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if label:
        ax.set_title(label, fontsize=11, loc="left", pad=4)
    ax.text(0.04, 0.96, metrics_str(zb, za),
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(fc="white", alpha=0.80, ec="none", pad=1.5))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.13, wspace=0.28)

scatter_ax(axes[0], z_spec, z_hare,
           xlabel=r"$z_{\rm spec}$", ylabel=r"$z_{\rm HARE}$",
           label="(a) HARE vs spec-$z$")
scatter_ax(axes[1], z_spec, z_eazy,
           xlabel=r"$z_{\rm spec}$", ylabel=r"$z_{\rm EAzY}$",
           label="(b) EAzY vs spec-$z$")
scatter_ax(axes[2], z_eazy, z_hare,
           xlabel=r"$z_{\rm EAzY}$", ylabel=r"$z_{\rm HARE}$",
           label="(c) HARE vs EAzY")

fig.suptitle("HARE vs EAzY on COSMOS2020 (spec-z subset)",
             fontsize=11, fontweight="bold")

fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nFigure saved: {OUT_PATH}")
plt.close(fig)