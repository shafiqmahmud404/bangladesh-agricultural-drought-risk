"""Shared helpers for the SMDI downscaling analysis (2001-2015).

Data layout (all on the same 0.05 deg grid, 100 x 125 pixels, origin 88.0E / 26.75N):
  chirps_YYYY_YYYY.tif   monthly CHIRPS precipitation (mm), one band per month
  static_*.tif           elevation, slope, sand, clay
  cells.csv              40 NASA POWER cells (footprints xmin..xmax, ymin..ymax)
  SMDI_with_cellid.csv   monthly GWETROOT per cell, 2001-2025
"""
import os
import numpy as np
import pandas as pd
from osgeo import gdal
from scipy import stats

gdal.UseExceptions()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = 2001, 2015
SEASON_OF_MONTH = {1: 'post', 2: 'post', 3: 'pre', 4: 'pre', 5: 'pre', 6: 'mon', 7: 'mon',
                   8: 'mon', 9: 'mon', 10: 'post', 11: 'post', 12: 'post'}


def p(*a):
    return os.path.join(ROOT, *a)


def read_stack(prefix, years):
    """Read monthly band stacks (e.g. 'chirps') for the 5-year files covering `years`."""
    files = sorted(f for f in os.listdir(ROOT) if f.startswith(prefix + '_') and f.endswith('.tif'))
    arrs, idx = [], []
    for f in files:
        ds = gdal.Open(p(f))
        for b in range(ds.RasterCount):
            name = ds.GetRasterBand(b + 1).GetDescription()   # e.g. p_200101
            ym = int(name.split('_')[-1])
            y, m = divmod(ym, 100)
            if y in years:
                a = ds.GetRasterBand(b + 1).ReadAsArray().astype('float64')
                a[a <= -9999] = np.nan          # GEE export uses -9999 outside the land area
                arrs.append(a)
                idx.append((y, m))
    order = np.argsort([y * 100 + m for y, m in idx])
    return np.stack([arrs[i] for i in order]), [idx[i] for i in order]


def read_static(name):
    a = gdal.Open(p(f'static_{name}.tif')).ReadAsArray().astype('float64')
    a[a <= -9999] = np.nan
    return a


def geotransform():
    ds = gdal.Open(p('static_elev.tif'))
    return ds.GetGeoTransform(), ds.GetProjection()


def bd_mask():
    return np.load(p('outputs_v2_1', 'bd_mask.npy'))


def cell_index_masks(shape):
    """Boolean pixel masks of each NASA POWER cell footprint (pixel centre inside the footprint)."""
    gt, _ = geotransform()
    ny, nx = shape
    xc = gt[0] + (np.arange(nx) + 0.5) * gt[1]
    yc = gt[3] + (np.arange(ny) + 0.5) * gt[5]
    X, Y = np.meshgrid(xc, yc)
    cells = pd.read_csv(p('cells.csv'))
    masks = {}
    for r in cells.itertuples():
        masks[r.cell_id] = (X >= r.xmin) & (X < r.xmax) & (Y >= r.ymin) & (Y < r.ymax)
    return cells, masks


# ---------------------------------------------------------------- drought indices
def smdi_from_sw(sw, months, base):
    """SMDI (Narasimhan & Srinivasan 2005) at monthly step for one series.
    sw: soil wetness series; months: calendar month of each value; base: boolean baseline mask."""
    sw = np.asarray(sw, float); months = np.asarray(months)
    sd = np.zeros_like(sw)
    for m in range(1, 13):
        k = months == m
        ref = sw[k & base]
        med, mn, mx = np.median(ref), ref.min(), ref.max()
        x = sw[k]
        lo = np.where(med - mn > 0, (x - med) / max(med - mn, 1e-12) * 100, 0.0)
        hi = np.where(mx - med > 0, (x - med) / max(mx - med, 1e-12) * 100, 0.0)
        sd[k] = np.where(x <= med, lo, hi)
    out = np.zeros_like(sw); prev = 0.0
    for i, v in enumerate(sd):
        prev = 0.5 * prev + v / 50.0
        out[i] = prev
    return out, sd


def spi_series(acc, months, base, min_nonzero=8):
    """Gamma-based SPI for an accumulated-precipitation series (mixed distribution for zeros).
    Fitted per calendar month on baseline years. Returns NaN where too few non-zero values."""
    acc = np.asarray(acc, float); months = np.asarray(months)
    out = np.full_like(acc, np.nan)
    for m in range(1, 13):
        k = months == m
        ref = acc[k & base & np.isfinite(acc)]
        nz = ref[ref > 0]
        if len(nz) < min_nonzero:
            continue
        q = 1 - len(nz) / len(ref)
        try:
            a, loc, scale = stats.gamma.fit(nz, floc=0)
        except Exception:
            continue
        x = acc[k]
        cdf = q + (1 - q) * stats.gamma.cdf(np.maximum(x, 0), a, loc=0, scale=scale)
        cdf = np.clip(cdf, 1e-6, 1 - 1e-6)
        out[k] = stats.norm.ppf(cdf)
        out[k] = np.where(np.isfinite(x), out[k], np.nan)
    return out


def spi_matrix(acc, months, base, min_nonzero=8):
    """Vectorised SPI for many series at once. acc: (T, N) accumulated precipitation.
    Gamma parameters by the Thom (1958) maximum-likelihood approximation used in the standard
    McKee et al. (1993) SPI; zeros handled with the mixed distribution q + (1-q)G(x)."""
    acc = np.asarray(acc, float); months = np.asarray(months)
    out = np.full_like(acc, np.nan)
    for m in range(1, 13):
        k = months == m
        ref = acc[k & base]                                    # (n_years, N)
        valid = np.isfinite(ref)
        pos = valid & (ref > 0)
        npos = pos.sum(0); nval = valid.sum(0)
        q = 1 - npos / np.maximum(nval, 1)
        x = np.where(pos, ref, np.nan)
        mean = np.nanmean(x, 0)
        A = np.log(mean) - np.nanmean(np.log(x), 0)
        A = np.maximum(A, 1e-6)
        alpha = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
        beta = mean / alpha
        xa = acc[k]
        cdf = q + (1 - q) * stats.gamma.cdf(np.maximum(xa, 0), alpha, scale=beta)
        z = stats.norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
        z[:, npos < min_nonzero] = np.nan
        z[~np.isfinite(xa)] = np.nan
        out[k] = z
    return out


def memory_filter(z, alpha):
    """Recursive filter F_t = alpha*F_{t-1} + z_t (NaN treated as 0), normalised to unit gain."""
    z = np.nan_to_num(np.asarray(z, float))
    out = np.zeros_like(z); prev = 0.0
    for i, v in enumerate(z):
        prev = alpha * prev + v
        out[i] = prev
    return out * np.sqrt(1 - alpha ** 2)


# ---------------------------------------------------------------- metrics
def r2(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def f1(y, yh, thr=-1.0):
    a, b = y <= thr, yh <= thr
    tp = np.sum(a & b); fp = np.sum(~a & b); fn = np.sum(a & ~b)
    return 2 * tp / max(2 * tp + fp + fn, 1)


def metrics(df, ycol='smdi', pcol='pred'):
    y, yh = df[ycol].values, df[pcol].values
    sm = df.groupby(['cell_id', 'season_year'])[[ycol, pcol]].mean()
    tail = df[ycol] <= -1
    return dict(R2=r2(y, yh), RMSE=np.sqrt(np.mean((y - yh) ** 2)), MAE=np.mean(np.abs(y - yh)),
                R2_season=r2(sm[ycol], sm[pcol]),
                tail_bias=float(np.mean(yh[tail] - y[tail])), F1=f1(y, yh))
