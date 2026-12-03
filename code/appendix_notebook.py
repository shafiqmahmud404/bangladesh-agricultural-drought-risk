# %% [markdown]
# # Appendix: Python code and outputs
# **Season-specific agricultural drought risk assessment at upazila level in Bangladesh using a machine learning-downscaled Soil Moisture Deficit Index**
#
# This notebook contains the complete code of the analysis (Chapters 4 and 5) with the outputs it produced.
# The cells were run from top to bottom in one Python session; the text, tables and figures below each cell are its outputs.
#
# | Step | Section | What is done |
# |---|---|---|
# | 1 | Data | load the NASA POWER soil wetness and the 0.05° rasters |
# | 2 | SMDI | calculate the SMDI and check the 2001–2025 series |
# | 3 | Predictors | rainfall indices (SPI, PCI, PAI, memory indices) for the 40 NASA POWER cells |
# | 4 | Models | Random Forest per season, leave-one-year-out and cell-wise cross-validation |
# | 5 | Accuracy experiments | other predictors and model settings that were tested |
# | 6 | SHAP | contribution of the predictors |
# | 7 | Downscaling | prediction for every 0.05° pixel and quantile correction |
# | 8 | Hazard | frequency, severity, Hazard Index, classes, uncertainty |
# | 9 | Validation | first comparison with independent drought information |
# | 10 | Exposure and vulnerability | eight indicators for the 544 upazilas, screening, indices |
# | 11 | Risk | Hazard × Exposure × Vulnerability, sensitivity, stable hotspots |
# | 12 | Upazila hazard and validation | hazard classes by upazila, FAO ASIS, INFORM, BMD station soil moisture |
# | 13 | Priority upazilas | dominant risk driver and first-priority upazilas |
# | 14 | Summary | main results |

# %% [markdown]
# ## 0. Setup
# **Google Colab only:** remove the `#` signs in the next cell and run it once. It connects Google Drive (the project folder
# `drought_features` must be in *My Drive*) and installs the packages that Colab does not have. On a local computer skip it.

# %%
# --- Google Colab only (remove the # signs) ---------------------------------
# from google.colab import drive
# drive.mount('/content/drive')
# %cd /content/drive/MyDrive/drought_features/code
# !pip -q install shap pymupdf
# !apt-get -qq install -y python3-gdal

# %%
# Packages used in this notebook
import os, re, difflib, itertools, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy import stats
from osgeo import gdal, ogr
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')
gdal.UseExceptions()
pd.set_option('display.width', 160)

# Folders: the notebook runs from the 'code' folder; data are in its parent folder
ROOT = os.path.abspath('..')
VAL = os.path.join(ROOT, 'validation_data')            # independent validation data
OUT = os.path.join(ROOT, 'outputs_notebook')           # results of this notebook
os.makedirs(OUT, exist_ok=True)

START, END = 2001, 2015                                 # analysis period
SEASONS = ['pre', 'mon', 'post']
SEASON_NAME = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
SEASON_MONTHS = {'pre': [3, 4, 5], 'mon': [6, 7, 8, 9], 'post': [10, 11, 12, 1, 2]}

import sklearn, shap, matplotlib, scipy, sys
print('Python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scipy', scipy.__version__)
print('scikit-learn', sklearn.__version__, '| shap', shap.__version__, '| matplotlib', matplotlib.__version__, '| GDAL', gdal.__version__)

# %% [markdown]
# ## 1. Data
# ### 1.1 NASA POWER root-zone soil wetness (GWETROOT) for the 40 grid cells

# %%
# The 40 NASA POWER cells (0.5° x 0.625°) whose centres are in Bangladesh
cells = pd.read_csv(os.path.join(ROOT, 'cells.csv'))
print(len(cells), 'cells')
cells.head()

# %%
# Monthly root-zone soil wetness (0-1) of every cell, January 2001 - December 2025
sm = pd.read_csv(os.path.join(ROOT, 'SMDI_with_cellid.csv'))
print(sm.shape, '| years', sm.year.min(), '-', sm.year.max(), '| missing values:', sm.isna().sum().sum())
sm.head()

# %% [markdown]
# ### 1.2 Raster data (0.05° grid, exported from Google Earth Engine)

# %%
def read_monthly(prefix, years):
    """Read the monthly GeoTIFF stacks '<prefix>_YYYY_YYYY.tif' for the given years.
    Returns an array (months, rows, cols) and the list of (year, month) of each layer."""
    layers, dates = [], []
    for fname in sorted(os.listdir(ROOT)):
        if fname.startswith(prefix + '_') and fname.endswith('.tif'):
            ds = gdal.Open(os.path.join(ROOT, fname))
            for b in range(1, ds.RasterCount + 1):
                code = ds.GetRasterBand(b).GetDescription()          # band name, e.g. 'p_200101'
                y, m = int(code[-6:-2]), int(code[-2:])
                if y in years:
                    a = ds.GetRasterBand(b).ReadAsArray().astype(float)
                    a[a <= -9999] = np.nan                           # -9999 = no data (sea, outside the land area)
                    layers.append(a); dates.append((y, m))
    order = np.argsort([y * 100 + m for y, m in dates])
    return np.stack([layers[i] for i in order]), [dates[i] for i in order]


def read_static(name):
    a = gdal.Open(os.path.join(ROOT, f'static_{name}.tif')).ReadAsArray().astype(float)
    a[a <= -9999] = np.nan
    return a


# CHIRPS monthly rainfall 2000-2025 (2000 is needed to accumulate the SPI of early 2001)
P, dates = read_monthly('chirps', set(range(2000, 2026)))
P_year = np.array([y for y, m in dates]); P_month = np.array([m for y, m in dates])
ref = gdal.Open(os.path.join(ROOT, 'static_elev.tif'))
GT, PROJ = ref.GetGeoTransform(), ref.GetProjection()
NROW, NCOL = P.shape[1], P.shape[2]
print('CHIRPS stack:', P.shape, '| first', dates[0], 'last', dates[-1], '| pixel size', GT[1], 'degree')

# Pixel centre coordinates and the Bangladesh mask
lon = GT[0] + (np.arange(NCOL) + 0.5) * GT[1]
lat = GT[3] + (np.arange(NROW) + 0.5) * GT[5]
LON, LAT = np.meshgrid(lon, lat)
bd_mask = np.load(os.path.join(ROOT, 'outputs_v2_1', 'bd_mask.npy'))
print('pixels inside Bangladesh:', bd_mask.sum())

# %%
# Which pixels belong to which NASA POWER cell (pixel centre inside the cell footprint)
cell_pixels = {}
for c in cells.itertuples():
    cell_pixels[c.cell_id] = (LON >= c.xmin) & (LON < c.xmax) & (LAT >= c.ymin) & (LAT < c.ymax)

# Map: mean annual rainfall 2001-2015 and the NASA POWER cells
annual_rain = np.nanmean(P[(P_year >= START) & (P_year <= END)], axis=0) * 12
extent = [GT[0], GT[0] + NCOL * GT[1], GT[3] + NROW * GT[5], GT[3]]
fig, ax = plt.subplots(figsize=(6, 6.5))
im = ax.imshow(np.where(bd_mask, annual_rain, np.nan), extent=extent, cmap='Blues')
for c in cells.itertuples():
    ax.add_patch(plt.Rectangle((c.xmin, c.ymin), c.xmax - c.xmin, c.ymax - c.ymin, fill=False, color='red', lw=0.8))
plt.colorbar(im, label='mean annual rainfall 2001-2015 (mm)', shrink=0.7)
ax.set_title('CHIRPS rainfall and the 40 NASA POWER cells'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
plt.show()

# %% [markdown]
# ## 2. Soil Moisture Deficit Index (SMDI)
# SMDI (Narasimhan & Srinivasan, 2005): the soil wetness of a month is compared with the median, minimum and maximum of the
# same calendar month in a baseline period, giving an anomaly SD between −100 and +100; the index carries half of the previous month:
# SMDI(t) = 0.5 · SMDI(t−1) + SD(t) / 50.

# %%
def smdi(sw, months, baseline):
    """SMDI for one monthly soil wetness series.
    sw: soil wetness values, months: calendar month of each value, baseline: True for the baseline months."""
    sw = np.asarray(sw, float); months = np.asarray(months)
    sd = np.zeros(len(sw))
    for m in range(1, 13):
        k = months == m
        ref = sw[k & baseline]
        med, lo, hi = np.median(ref), ref.min(), ref.max()
        x = sw[k]
        below = (x - med) / (med - lo) * 100 if med > lo else 0 * x       # drier than the median
        above = (x - med) / (hi - med) * 100 if hi > med else 0 * x       # wetter than the median
        sd[k] = np.where(x <= med, below, above)
    out = np.zeros(len(sw)); prev = 0.0
    for i in range(len(sw)):                                              # recursive accumulation
        prev = 0.5 * prev + sd[i] / 50
        out[i] = prev
    return out


# SMDI with the full 2001-2025 baseline (as first calculated) and check against the values in the input file
sm = sm.sort_values(['cell_id', 'year', 'month']).reset_index(drop=True)
sm['smdi_full'] = np.nan
for cid, d in sm.groupby('cell_id'):
    sm.loc[d.index, 'smdi_full'] = smdi(d.gwetroot, d.month, np.ones(len(d), bool))
print('largest difference to the SMDI in the input file:', round((sm.smdi_full - sm.smdi).abs().max(), 5))

# %% [markdown]
# ### 2.1 The NASA POWER series after 2015
# Annual means over the 40 cells: soil wetness and SMDI jump after 2015 while CHIRPS rainfall does not.

# %%
# CHIRPS rainfall averaged over each cell footprint, per month
rain_cell = pd.DataFrame([dict(cell_id=cid, year=y, month=m, rain=np.nanmean(P[t][mask]))
                          for cid, mask in cell_pixels.items() for t, (y, m) in enumerate(dates) if y >= START])
annual = sm.merge(rain_cell, on=['cell_id', 'year', 'month']).groupby('year')[['gwetroot', 'smdi_full', 'rain']].mean()
display(annual.round(3))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
ax[0].plot(annual.index, annual.gwetroot, 'o-'); ax[0].set_title('GWETROOT (NASA POWER)')
ax[1].plot(annual.index, annual.smdi_full, 'o-', color='C1'); ax[1].set_title('SMDI, 2001-2025 baseline')
ax[2].plot(annual.index, annual.rain, 'o-', color='C2'); ax[2].set_title('CHIRPS rainfall (mm/month)')
for a in ax:
    a.axvline(2015.5, ls='--', color='grey')
plt.tight_layout(); plt.show()

before, after = annual.loc[2001:2015].mean(), annual.loc[2016:2025].mean()
print('mean 2001-2015 vs 2016-2025:'); print(pd.DataFrame({'2001-2015': before, '2016-2025': after, 'change': after - before}).round(3))

# %% [markdown]
# The shift is not seen in the rainfall, so the analysis uses **2001–2015** and the SMDI is recalculated with a 2001–2015 baseline.

# %%
# Keep 2001-2015 and recalculate SMDI with the 2001-2015 baseline
sm15 = sm[(sm.year >= START) & (sm.year <= END)].copy()
sm15['smdi'] = np.nan
for cid, d in sm15.groupby('cell_id'):
    sm15.loc[d.index, 'smdi'] = smdi(d.gwetroot, d.month, np.ones(len(d), bool))

# Seasons: Jan-Feb belong to the post-monsoon season of the previous year
month_to_season = {m: s for s, ms in SEASON_MONTHS.items() for m in ms}
sm15['season'] = sm15.month.map(month_to_season)
sm15['season_year'] = np.where(sm15.month <= 2, sm15.year - 1, sm15.year)

summary = pd.DataFrame({
    '2001-2025 baseline': [sm15.smdi_full.mean(), sm15.smdi_full.std(), (sm15.smdi_full <= -1).mean() * 100, (sm15.smdi_full <= -2).mean() * 100],
    '2001-2015 baseline': [sm15.smdi.mean(), sm15.smdi.std(), (sm15.smdi <= -1).mean() * 100, (sm15.smdi <= -2).mean() * 100]},
    index=['mean', 'standard deviation', '% months <= -1.0', '% months <= -2.0'])
print('SMDI of 2001-2015 (Table 6)'); summary.round(2)

# %% [markdown]
# ## 3. Predictors for the 40 cells
# All predictors are computed from CHIRPS rainfall averaged over the footprint of each cell, so that they have the same
# spatial support as the soil wetness. SPI uses a gamma distribution fitted per calendar month on 2001–2015
# (maximum-likelihood approximation of Thom, 1958).

# %%
def spi(acc, months, baseline, min_nonzero=8):
    """Standardized Precipitation Index for an array of accumulated rainfall (time x series).
    A mixed distribution handles months without rain: probability = q + (1 - q) * Gamma(x)."""
    acc = np.asarray(acc, float); out = np.full(acc.shape, np.nan)
    for m in range(1, 13):
        k = months == m
        ref = acc[k & baseline]
        positive = ref > 0
        n_pos = positive.sum(0)
        q = 1 - n_pos / np.maximum(np.isfinite(ref).sum(0), 1)               # share of zero-rain years
        x = np.where(positive, ref, np.nan)
        mean = np.nanmean(x, 0)
        A = np.maximum(np.log(mean) - np.nanmean(np.log(x), 0), 1e-6)
        alpha = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)                        # Thom (1958) shape
        beta = mean / alpha                                                   # scale
        prob = q + (1 - q) * stats.gamma.cdf(np.maximum(acc[k], 0), alpha, scale=beta)
        z = stats.norm.ppf(np.clip(prob, 1e-6, 1 - 1e-6))
        z[:, n_pos < min_nonzero] = np.nan                                    # too few rainy years
        z[~np.isfinite(acc[k])] = np.nan
        out[k] = z
    return out


def memory_index(spi1, a):
    """Soil-moisture memory index: M(t) = a * M(t-1) + SPI-1(t), scaled to unit variance."""
    s = np.nan_to_num(spi1)
    out = np.zeros_like(s); prev = 0.0
    for t in range(len(s)):
        prev = a * prev + s[t]
        out[t] = prev
    return out * np.sqrt(1 - a ** 2)


baseline = (P_year >= START) & (P_year <= END)
statics = {name: read_static(name) for name in ['elev', 'slope', 'sand', 'clay']}

rows = []
for cid, mask in cell_pixels.items():
    rain = np.nanmean(P[:, mask], axis=1)                     # cell-mean rainfall, 2000-2025
    f = pd.DataFrame({'year': P_year, 'month': P_month, 'precip': rain})
    for w in [1, 2, 3, 4, 6, 9, 12]:                          # SPI over 1 to 12 months
        acc = f.precip.rolling(w).sum().values
        f[f'spi{w}'] = spi(acc[:, None], P_month, baseline)[:, 0]
    for m in range(1, 13):                                    # Precipitation Condition and Anomaly Index
        k = (P_month == m); r = rain[k & baseline]
        f.loc[k, 'pci'] = (rain[k] - r.min()) / (r.max() - r.min()) * 100
        f.loc[k, 'pai'] = (rain[k] - r.mean()) / r.mean() * 100 if r.mean() >= 1 else np.nan
    for a in [0.5, 0.7, 0.85]:                                # memory indices
        f[f'mem{int(a * 100)}'] = memory_index(f.spi1.values, a)
    f['precip_l1'] = f.precip.shift(1)                        # lagged values
    f['spi1_l1'], f['spi1_l2'] = f.spi1.shift(1), f.spi1.shift(2)
    f['spi3_l1'], f['spi3_l2'], f['spi6_l1'] = f.spi3.shift(1), f.spi3.shift(2), f.spi6.shift(1)
    for name, arr in statics.items():
        f[name] = np.nanmean(arr[mask])
    f['cell_id'] = cid
    rows.append(f[(f.year >= START) & (f.year <= END)])
pred_cells = pd.concat(rows)

data = sm15.merge(pred_cells, on=['cell_id', 'year', 'month'])
data['month_sin'] = np.sin(2 * np.pi * data.month / 12)
data['month_cos'] = np.cos(2 * np.pi * data.month / 12)
data = data.sort_values(['cell_id', 'year', 'month']).reset_index(drop=True)
# Save the training table and read it back, so that all models below use exactly the stored values
data.to_csv(os.path.join(OUT, 'training_table.csv'), index=False)
data = pd.read_csv(os.path.join(OUT, 'training_table.csv'))
print(data.shape, 'cell-months')
data[['cell_id', 'year', 'month', 'season', 'gwetroot', 'smdi', 'spi3', 'spi6', 'mem70', 'precip']].head()

# %%
# Predictor sets: the initial 18 predictors and the 7 memory predictors added later
P18 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
       'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
P25 = P18 + ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']

# Correlation of SMDI with single predictors, per season (Table 7)
corr = pd.DataFrame({SEASON_NAME[s]: data[data.season == s][['spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'mem70', 'mem85', 'precip']]
                     .corrwith(data[data.season == s].smdi) for s in SEASONS})
print('Correlation with SMDI, 2001-2015 (cell-months)')
corr.round(2)

# %% [markdown]
# ## 4. Random Forest models and cross-validation
# One model per season. **Leave-one-year-out (LOYO):** each season-year is withheld in turn for all cells, the model is trained
# on the other years and predicts the withheld year (a random split would place almost identical neighbouring months in training
# and test data). Metrics: R², RMSE, MAE, R² of season means, tail bias (mean error in months with SMDI ≤ −1) and the F1 score for
# detecting months with SMDI ≤ −1.

# %%
def r2(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def f1(y, yhat, threshold=-1.0):
    obs, pred = np.asarray(y) <= threshold, np.asarray(yhat) <= threshold
    tp, fp, fn = np.sum(obs & pred), np.sum(~obs & pred), np.sum(obs & ~pred)
    return 2 * tp / max(2 * tp + fp + fn, 1)


def scores(d, col='pred'):
    """All accuracy measures for one season (d: rows of that season with columns smdi and the prediction)."""
    seas = d.groupby(['cell_id', 'season_year'])[['smdi', col]].mean()
    dry = d.smdi <= -1
    return {'R2': r2(d.smdi, d[col]), 'RMSE': np.sqrt(np.mean((d.smdi - d[col]) ** 2)), 'MAE': np.mean(np.abs(d.smdi - d[col])),
            'R2 season means': r2(seas.smdi, seas[col]), 'tail bias': np.mean(d[col][dry] - d.smdi[dry]),
            'F1 (<= -1)': f1(d.smdi, d[col]), 'F1 (<= -2)': f1(d.smdi, d[col], -2.0)}


def random_forest(settings):
    """Random Forest with median imputation of missing predictors (fitted on the training data only)."""
    return make_pipeline(SimpleImputer(strategy='median'),
                         RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, **settings))


def linear_model():
    return make_pipeline(SimpleImputer(strategy='median'), LinearRegression())


def loyo(make_model, predictors, table=data):
    """Leave-one-year-out predictions, one model per season."""
    pred = pd.Series(np.nan, index=table.index)
    for s in SEASONS:
        d = table[table.season == s]
        for year in sorted(d.season_year.unique()):
            train, test = d[d.season_year != year], d[d.season_year == year]
            model = make_model().fit(train[predictors], train.smdi)
            pred[test.index] = model.predict(test[predictors])
    return pred


# Random Forest settings: used for all adopted models (300 trees, fixed in advance).
# A more regularized setting is tested in Section 5.2.
RF_SETTINGS = dict(max_depth=12, min_samples_leaf=10, max_features=0.5)
RF_REGULARIZED = dict(max_depth=8, min_samples_leaf=30, max_features=0.33)

# %%
# Leave-one-year-out cross-validation (this takes a few minutes)
models = {
    'RF, 18 predictors (initial model)':  (lambda: random_forest(RF_SETTINGS), P18),
    'RF, 25 predictors (adopted model)':  (lambda: random_forest(RF_SETTINGS), P25),
    'Linear regression, 25 predictors':   (linear_model, P25),
}
loyo_pred, results = {}, []
for name, (make_model, predictors) in models.items():
    loyo_pred[name] = loyo(make_model, predictors)
    data['pred'] = loyo_pred[name]
    for s in SEASONS:
        results.append({'model': name, 'season': SEASON_NAME[s], **scores(data[data.season == s])})
    print('done:', name)
loyo_results = pd.DataFrame(results)
loyo_results.to_csv(os.path.join(OUT, 'loyo_results.csv'), index=False)
loyo_results.round(3)

# %% [markdown]
# **F1 after quantile correction.** The hazard maps use quantile-corrected estimates (Section 7). To measure how well the
# *corrected* values detect drought months, the correction is learned inside each training fold (out-of-bag predictions of the
# training years versus their observations) and applied to the withheld year.

# %%
def quantile_map(x, from_values, to_values):
    """Map values x from the distribution of from_values to that of to_values (101 quantiles, linear beyond the ends)."""
    q = np.linspace(0, 100, 101)
    qf, qt = np.percentile(from_values, q), np.percentile(to_values, q)
    y = np.interp(x, qf, qt)
    y = np.where(x < qf[0], qt[0] + (x - qf[0]), y)
    return np.where(x > qf[-1], qt[-1] + (x - qf[-1]), y)


corrected = pd.Series(np.nan, index=data.index)
for s in SEASONS:
    d = data[data.season == s]
    for year in sorted(d.season_year.unique()):
        train, test = d[d.season_year != year], d[d.season_year == year]
        imp = SimpleImputer(strategy='median').fit(train[P25])
        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, oob_score=True, **RF_SETTINGS)
        rf.fit(imp.transform(train[P25]), train.smdi)
        raw = rf.predict(imp.transform(test[P25]))
        corrected[test.index] = quantile_map(raw, rf.oob_prediction_, train.smdi)
data['pred'] = corrected
qm_results = pd.DataFrame([{'season': SEASON_NAME[s], **scores(data[data.season == s])} for s in SEASONS])
print('Adopted model, LOYO predictions after quantile correction:')
qm_results.round(3)

# %%
# Figure: observed versus predicted SMDI (adopted model) and the Bangladesh mean per year
data['pred'] = loyo_pred['RF, 25 predictors (adopted model)']
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for j, s in enumerate(SEASONS):
    d = data[data.season == s]
    ax[0, j].scatter(d.smdi, d.pred, s=5, alpha=0.35); ax[0, j].plot([-4, 4], [-4, 4], 'k--')
    ax[0, j].set_title(f'{SEASON_NAME[s]}: observed vs predicted (LOYO)'); ax[0, j].set_xlabel('observed'); ax[0, j].set_ylabel('predicted')
    yearly = d.groupby('season_year')[['smdi', 'pred']].mean()
    ax[1, j].plot(yearly.index, yearly.smdi, 'o-', label='observed'); ax[1, j].plot(yearly.index, yearly.pred, 's--', label='predicted')
    ax[1, j].set_title(f'{SEASON_NAME[s]}: Bangladesh mean by year'); ax[1, j].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 4.1 Cell-wise (spatial) cross-validation
# The 40 cells are split at random into five groups; each group is withheld in turn. This tests the transfer to unseen locations.

# %%
rng = np.random.default_rng(0)
cell_ids = data.cell_id.unique(); rng.shuffle(cell_ids)
group = {cid: i % 5 for i, cid in enumerate(cell_ids)}
data['group'] = data.cell_id.map(group)
rows = []
for label, settings in [('adopted model', RF_SETTINGS), ('regularized RF (tested in Section 5.2)', RF_REGULARIZED)]:
    data['pred'] = np.nan
    for s in SEASONS:
        d = data[data.season == s]
        for g in range(5):
            train, test = d[d.group != g], d[d.group == g]
            data.loc[test.index, 'pred'] = random_forest(settings).fit(train[P25], train.smdi).predict(test[P25])
    rows += [{'model': label, 'season': SEASON_NAME[s], **scores(data[data.season == s])} for s in SEASONS]
cellwise_all = pd.DataFrame(rows)
cellwise = cellwise_all[cellwise_all.model == 'adopted model'].drop(columns='model')
cellwise_all.to_csv(os.path.join(OUT, 'cellwise_results.csv'), index=False)
cellwise_all.round(3)

# %% [markdown]
# ## 5. Accuracy experiments
# Ideas tested to raise the accuracy, each with the same leave-one-year-out test (R² per season: pre-monsoon / monsoon / post-monsoon).
# ### 5.1 Additional predictors

# %%
# (a) Regional rainfall context: SPI and memory index of rainfall averaged over 1° and 2° boxes around each cell,
#     and of the national mean rainfall
def spi_and_memory(rain, tag):
    out = {f'{tag}_spi3': spi(pd.Series(rain).rolling(3).sum().values[:, None], P_month, baseline)[:, 0],
           f'{tag}_spi6': spi(pd.Series(rain).rolling(6).sum().values[:, None], P_month, baseline)[:, 0]}
    out[f'{tag}_mem70'] = memory_index(spi(rain[:, None], P_month, baseline)[:, 0], 0.7)
    return out


national = spi_and_memory(np.nanmean(P.reshape(len(P), -1), axis=1), 'nat')
extra = []
for c in cells.itertuples():
    f = {'cell_id': c.cell_id, 'year': P_year, 'month': P_month, **national}
    for half, tag in [(0.5, 'box1'), (1.0, 'box2')]:
        box = (np.abs(LON - c.lon) <= half) & (np.abs(LAT - c.lat) <= half)
        f.update(spi_and_memory(np.nanmean(P[:, box], axis=1), tag))
    extra.append(pd.DataFrame(f))
extra = pd.concat(extra)

# (b) Vegetation, land surface temperature, PET and maximum temperature anomalies (per cell and calendar month)
for prefix, tag in [('ndvi', 'ndvi'), ('lst', 'lst'), ('tc_pet', 'pet'), ('tc_tmmx', 'tmax')]:
    A, adates = read_monthly(prefix, set(range(START, END + 1)))
    if prefix == 'lst':
        A[A < -30] = np.nan
    rows = []
    for cid, mask in cell_pixels.items():
        v = pd.DataFrame({'cell_id': cid, 'year': [y for y, m in adates], 'month': [m for y, m in adates], 'v': np.nanmean(A[:, mask], axis=1)})
        v[f'{tag}_z'] = v.groupby('month').v.transform(lambda x: (x - x.mean()) / x.std())   # standardized anomaly
        v[f'{tag}_z_l1'] = v[f'{tag}_z'].shift(1)
        rows.append(v.drop(columns='v'))
    extra = extra.merge(pd.concat(rows), on=['cell_id', 'year', 'month'], how='left')

data_x = data.merge(extra, on=['cell_id', 'year', 'month'], how='left')
groups = {'+ regional (1° and 2° boxes)': ['box1_spi3', 'box1_spi6', 'box1_mem70', 'box2_spi3', 'box2_spi6', 'box2_mem70'],
          '+ national mean': ['nat_spi3', 'nat_spi6', 'nat_mem70'],
          '+ NDVI and LST anomalies': ['ndvi_z', 'ndvi_z_l1', 'lst_z', 'lst_z_l1'],
          '+ PET and Tmax anomalies': ['pet_z', 'pet_z_l1', 'tmax_z', 'tmax_z_l1']}
rows = []
for name, cols in [('25 predictors (reference)', [])] + list(groups.items()):
    data_x['pred'] = loyo(lambda: random_forest(RF_SETTINGS), P25 + cols, data_x)
    rows.append({'predictors': name, **{SEASON_NAME[s]: r2(data_x[data_x.season == s].smdi, data_x[data_x.season == s].pred) for s in SEASONS}})
    print('done:', name)
print('R2 (LOYO), Random Forest, 25 predictors + the added group:')
pd.DataFrame(rows).round(3)

# %% [markdown]
# None of the additional predictors improves the model: the regional and national rainfall indices describe whole years, which lets
# the forest memorize years, and the vegetation and temperature anomalies add nothing. They are not used.
# ### 5.2 Model type and settings

# %%
monotone = [1 if p.startswith(('spi', 'mem')) else 0 for p in P25]     # SMDI should not decrease when SPI increases
candidates = {
    'RF, adopted settings (depth 12, leaf 10, 50% predictors)': lambda: random_forest(RF_SETTINGS),
    'RF, regularized (depth 8, leaf 30, 33% predictors)': lambda: random_forest(RF_REGULARIZED),
    'RF, strongly regularized (leaf 50, 33% predictors)': lambda: random_forest(dict(max_depth=None, min_samples_leaf=50, max_features=0.33)),
    'Ridge regression': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
    'Gradient boosting, monotonic in SPI': lambda: make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.03, max_depth=3, min_samples_leaf=40, l2_regularization=1.0, monotonic_cst=monotone, random_state=42)),
}
rows = []
for name, make_model in candidates.items():
    data['pred'] = loyo(make_model, P25)
    rows.append({'model': name, **{SEASON_NAME[s]: r2(data[data.season == s].smdi, data[data.season == s].pred) for s in SEASONS},
                 'F1 pre/mon/post': ' / '.join(f'{f1(data[data.season == s].smdi, data[data.season == s].pred):.2f}' for s in SEASONS)})
    print('done:', name)
print('R2 (LOYO), 25 predictors:')
pd.DataFrame(rows).round(3)

# %% [markdown]
# The regularized forest predicts unseen **years** slightly better, but the cell-wise test in Section 4.1 shows that it predicts unseen
# **locations** clearly worse (lower cell-wise R²). The downscaling depends on the transfer to new locations, so it was not adopted.
# ### 5.3 Nested tuning (honest estimate of the gain from choosing the settings)
# The settings above were compared on the same withheld years. In the nested test the setting is chosen **inside** each training
# set (5-fold cross-validation grouped by year over 12 settings) and only then used to predict the withheld year.

# %%
grid = [dict(min_samples_leaf=l, max_features=f, max_depth=d) for l, f, d in itertools.product([10, 30, 50], [0.33, 0.5], [8, 12])]
data['pred'] = np.nan; chosen = []
for s in SEASONS:
    d = data[data.season == s]
    for year in sorted(d.season_year.unique()):
        train, test = d[d.season_year != year], d[d.season_year == year]
        imp = SimpleImputer(strategy='median').fit(train[P25]); X, y = imp.transform(train[P25]), train.smdi.values
        errors = []
        for g in grid:                                                   # inner cross-validation
            sse = 0
            for a, b in GroupKFold(5).split(X, y, train.season_year):
                m = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1, **g).fit(X[a], y[a])
                sse += np.sum((m.predict(X[b]) - y[b]) ** 2)
            errors.append(sse)
        best = grid[int(np.argmin(errors))]; chosen.append(best)
        m = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, **best).fit(X, y)
        data.loc[test.index, 'pred'] = m.predict(imp.transform(test[P25]))
    print('done:', SEASON_NAME[s])
nested = pd.DataFrame([{'season': SEASON_NAME[s], **scores(data[data.season == s])} for s in SEASONS])
print('Settings chosen in the inner loops (count):')
print(pd.DataFrame(chosen).value_counts().head(5))
nested.round(3)

# %% [markdown]
# ## 6. Contribution of the predictors (SHAP)
# The final seasonal models are trained on all 2001–2015 data. SHAP values (TreeExplainer) are computed for 400 random cell-months per season.

# %%
final_models = {s: random_forest(RF_SETTINGS).fit(data[data.season == s][P25], data[data.season == s].smdi) for s in SEASONS}
initial_models = {s: random_forest(RF_SETTINGS).fit(data[data.season == s][P18], data[data.season == s].smdi) for s in SEASONS}

importance = {}
for s in SEASONS:
    sample = data[data.season == s].sample(n=400, random_state=42)
    X = pd.DataFrame(final_models[s][0].transform(sample[P25]), columns=P25)
    values = shap.TreeExplainer(final_models[s][-1]).shap_values(X)
    importance[SEASON_NAME[s]] = pd.Series(np.abs(values).mean(0), index=P25)
    shap.summary_plot(values, X, show=False, plot_size=(7, 7), max_display=15)
    plt.title(f'SHAP summary, {SEASON_NAME[s]} model'); plt.tight_layout(); plt.show()

# %%
# Ranking of the predictors by mean |SHAP| (1 = most important)
ranking = pd.DataFrame({s: v.rank(ascending=False).astype(int) for s, v in importance.items()})
ranking.sort_values('Pre-monsoon').head(12)

# %% [markdown]
# ## 7. Downscaling to 0.05° and quantile correction
# The predictors are calculated for every land pixel exactly as for the cells, the seasonal models predict SMDI for every pixel and
# month of 2001–2025, and the seasonal means are corrected by quantile mapping calibrated at the scale of the NASA POWER cells
# (2001–2015). The hazard uses 2001–2015; 2016–2025 is used only to test the persistence of the pattern.

# %%
# Pixel predictors (every land pixel with CHIRPS data)
valid = np.all(np.isfinite(P), axis=0)
rows_, cols_ = np.where(valid); NPIX = len(rows_)
rain = P[:, rows_, cols_]                                      # (months, pixels)
px = {'precip': rain, 'precip_l1': np.vstack([np.full((1, NPIX), np.nan), rain[:-1]])}
for w in [1, 2, 3, 4, 6, 9, 12]:
    px[f'spi{w}'] = spi(pd.DataFrame(rain).rolling(w).sum().values, P_month, baseline)
pci, pai = np.full(rain.shape, np.nan), np.full(rain.shape, np.nan)
for m in range(1, 13):
    k = P_month == m; r = rain[k & baseline]
    lo, hi, mu = r.min(0), r.max(0), r.mean(0)
    pci[k] = np.where(hi > lo, (rain[k] - lo) / np.where(hi > lo, hi - lo, 1) * 100, 0)
    pai[k] = np.where(mu >= 1, (rain[k] - mu) / np.where(mu >= 1, mu, 1) * 100, np.nan)
px['pci'], px['pai'] = pci, pai
for a in [0.5, 0.7, 0.85]:
    px[f'mem{int(a * 100)}'] = memory_index(px['spi1'], a)
lag = lambda a, n: np.vstack([np.full((n, NPIX), np.nan), a[:-n]])
px['spi1_l1'], px['spi1_l2'], px['spi3_l1'] = lag(px['spi1'], 1), lag(px['spi1'], 2), lag(px['spi3'], 1)
px['spi3_l2'], px['spi6_l1'] = lag(px['spi3'], 2), lag(px['spi6'], 1)
for name, arr in statics.items():
    px[name] = np.broadcast_to(arr[rows_, cols_], rain.shape)
px['month_sin'] = np.broadcast_to(np.sin(2 * np.pi * P_month / 12)[:, None], rain.shape)
px['month_cos'] = np.broadcast_to(np.cos(2 * np.pi * P_month / 12)[:, None], rain.shape)
keep = P_year >= START                                        # drop the year 2000 (only needed for accumulation)
px = {k: v[keep].astype('float32') for k, v in px.items()}    # 32-bit floats to save memory (~8 million values per predictor)
YEAR, MONTH = P_year[keep], P_month[keep]
SEASON_YEAR = np.where(MONTH <= 2, YEAR - 1, YEAR)
in_bd = bd_mask[rows_, cols_]
print('pixels with predictors:', NPIX, '| inside Bangladesh:', in_bd.sum(), '| months:', len(YEAR))

# %%
def downscale(models, predictors):
    """Monthly SMDI for every pixel (months x pixels) with the seasonal models."""
    out = np.full((len(YEAR), NPIX), np.nan, dtype='float32')
    for s in SEASONS:
        for t in np.where(np.isin(MONTH, SEASON_MONTHS[s]))[0]:
            out[t] = models[s].predict(np.column_stack([px[p][t] for p in predictors]))
    return out


def seasonal_means(monthly, s):
    """Seasonal mean for every complete season-year (rows) and pixel (columns)."""
    years = list(range(2001, 2026)) if s != 'post' else list(range(2001, 2025))
    return years, np.array([np.nanmean(monthly[np.isin(MONTH, SEASON_MONTHS[s]) & (SEASON_YEAR == y)], axis=0) for y in years])


observed_season = data.groupby(['season', 'cell_id', 'season_year']).smdi.mean()
pixel_cell = {cid: np.where(mask[rows_, cols_])[0] for cid, mask in cell_pixels.items()}

corrected_smdi = {}                    # (model, season) -> (years, corrected seasonal means)
qm_table = []
for label, models, predictors in [('final', final_models, P25), ('initial', initial_models, P18)]:
    monthly = downscale(models, predictors)
    for s in SEASONS:
        years, S = seasonal_means(monthly, s)
        last = 2014 if s == 'post' else 2015
        est, obs = [], []                                   # cell-footprint means vs observations, 2001-2015
        for cid, pix in pixel_cell.items():
            for i, y in enumerate(years):
                if y <= last:
                    est.append(np.nanmean(S[i, pix])); obs.append(observed_season.loc[(s, cid, y)])
        est, obs = np.array(est), np.array(obs)
        corrected_smdi[(label, s)] = (years, quantile_map(S, est, obs))
        if label == 'final':
            est_c = quantile_map(est, est, obs)
            sev = lambda a: np.mean(-a[a <= -1])
            for name, v in [('observed', obs), ('fine-scale, uncorrected', est), ('fine-scale, corrected', est_c)]:
                qm_table.append({'season': SEASON_NAME[s], 'dataset': name, 'mean': v.mean(), 'std': v.std(),
                                 'drought frequency %': np.mean(v <= -1) * 100, 'mean |SMDI| in drought': sev(v)})
    print('downscaled:', label)
print('Seasonal-mean SMDI at the scale of the NASA POWER cells, 2001-2015 (Table 10):')
pd.DataFrame(qm_table).round(2)

# %% [markdown]
# ## 8. Drought hazard
# Frequency = share of seasons with seasonal-mean SMDI ≤ −1; severity = mean |SMDI| in those seasons; Hazard Index = mean of the
# min–max normalized frequency and severity; five classes by Jenks natural breaks (exact Fisher–Jenks).

# %%
def minmax(a):
    return (a - np.nanmin(a)) / (np.nanmax(a) - np.nanmin(a))


def hazard(S, threshold=-1.0):
    """S: seasonal-mean SMDI (seasons x pixels). Returns frequency, severity and the Hazard Index."""
    dry = S <= threshold
    frequency = dry.mean(0)
    severity = np.where(dry.any(0), np.sum(np.where(dry, -S, 0), 0) / np.maximum(dry.sum(0), 1), 0.0)
    return frequency, severity, 0.5 * (minmax(frequency) + minmax(severity))


def jenks(values, k=5):
    """Exact Fisher-Jenks breaks (values rounded to 0.001 and weighted by their count)."""
    v, w = np.unique(np.round(values[np.isfinite(values)], 3), return_counts=True)
    n = len(v)
    W, S1, S2 = np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(w * v)], np.r_[0, np.cumsum(w * v * v)]
    ssd = lambda i, j: (S2[j + 1] - S2[i]) - (S1[j + 1] - S1[i]) ** 2 / (W[j + 1] - W[i])   # within-class sum of squares
    D = np.full((k, n), np.inf); start = np.zeros((k, n), int)
    D[0] = ssd(np.zeros(n, int), np.arange(n))
    for c in range(1, k):
        for j in range(c, n):
            i = np.arange(c, j + 1); cost = D[c - 1, i - 1] + ssd(i, j)
            b = np.argmin(cost); D[c, j] = cost[b]; start[c, j] = i[b]
    cuts, j = [], n - 1
    for c in range(k - 1, 0, -1):
        cuts.append(start[c, j]); j = start[c, j] - 1
    return np.r_[v[0], [v[s - 1] for s in sorted(cuts)], v[-1]]


def classify(values, breaks):
    return np.searchsorted(breaks[1:-1], values, side='left') + 1     # 1 = Very Low ... 5 = Very High


def to_map(values):
    """Put values of the Bangladesh pixels back on the grid for plotting."""
    a = np.full((NROW, NCOL), np.nan); a[rows_[in_bd], cols_[in_bd]] = values
    return a


hz = {}
for label in ['final', 'initial']:
    for s in SEASONS:
        years, S = corrected_smdi[(label, s)]
        sel = [i for i, y in enumerate(years) if y <= (2014 if s == 'post' else 2015)]
        S15 = S[sel][:, in_bd]
        fr, sv, H = hazard(S15)
        hz[(label, s)] = dict(S=S15, freq=fr, sev=sv, H=H, cls=classify(H, jenks(H)))
for s in SEASONS:
    c = hz[('final', s)]['cls']
    print(f'{SEASON_NAME[s]:13s} class shares (%):', ' '.join(f'{(c == k).mean() * 100:5.1f}' for k in range(1, 6)),
          f'| max frequency {hz[("final", s)]["freq"].max():.2f} | max severity {hz[("final", s)]["sev"].max():.2f}')

# %%
# Figure: frequency, severity and Hazard Index class (final model, 2001-2015)
class_cmap = ListedColormap(['#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#b30000']); class_norm = BoundaryNorm(np.arange(0.5, 6), 5)
labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
fig, ax = plt.subplots(3, 3, figsize=(14, 15))
for i, s in enumerate(SEASONS):
    h = hz[('final', s)]
    for j, (key, title) in enumerate([('freq', 'drought frequency'), ('sev', 'severity (mean |SMDI|)'), ('cls', 'Hazard class')]):
        if key == 'cls':
            im = ax[i, j].imshow(to_map(h[key]), extent=extent, cmap=class_cmap, norm=class_norm)
            cb = plt.colorbar(im, ax=ax[i, j], shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
        else:
            im = ax[i, j].imshow(to_map(h[key]), extent=extent, cmap='YlOrRd'); plt.colorbar(im, ax=ax[i, j], shrink=0.6)
        ax[i, j].set_title(f'{SEASON_NAME[s]}: {title}'); ax[i, j].set_xlim(88, 93); ax[i, j].set_ylim(20.5, 26.75)
plt.tight_layout(); plt.show()

# %%
# Save the hazard layers as GeoTIFF (bands: frequency, severity, Hazard Index, class)
for s in SEASONS:
    h = hz[('final', s)]
    ds = gdal.GetDriverByName('GTiff').Create(os.path.join(OUT, f'hazard_{s}_2001_2015.tif'), NCOL, NROW, 4, gdal.GDT_Float32)
    ds.SetGeoTransform(GT); ds.SetProjection(PROJ)
    for b, key in enumerate(['freq', 'sev', 'H', 'cls'], start=1):
        band = ds.GetRasterBand(b); band.WriteArray(np.nan_to_num(to_map(h[key].astype(float)), nan=-9999)); band.SetNoDataValue(-9999)
    ds = None
print('GeoTIFFs written to', OUT)

# %% [markdown]
# ### 8.1 Sensitivity to the aggregation rule and to the predictor set (Table 12)

# %%
def agreement(c0, c, k=5):
    """Same class, same or adjacent class, 'Very High' retained (%) and quadratic-weighted kappa."""
    O = np.zeros((k, k))
    for a, b in zip(c0, c):
        O[a - 1, b - 1] += 1
    Wt = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return {'same class %': np.mean(c0 == c) * 100, 'same or adjacent %': np.mean(np.abs(c0 - c) <= 1) * 100,
            'Very High retained %': np.mean(c[c0 == 5] == 5) * 100, 'weighted kappa': 1 - (Wt * O).sum() / (Wt * E).sum()}


rows = []
for s in SEASONS:
    h = hz[('final', s)]
    alternatives = {'Mean, 18-predictor model': hz[('initial', s)]['H'], 'Product': minmax(h['freq']) * minmax(h['sev']),
                    'Frequency only': h['freq'], 'Severity only': h['sev']}
    for name, v in alternatives.items():
        rows.append({'season': SEASON_NAME[s], 'rule': name, 'Spearman rho': stats.spearmanr(v, h['H'])[0],
                     **agreement(h['cls'], classify(v, jenks(v)))})
pd.DataFrame(rows).round(2)

# %% [markdown]
# ### 8.2 Sampling uncertainty (year bootstrap) and persistence with the 2001–2025 record (Table 13)

# %%
rows, p_very_high = [], {}
for s in SEASONS:
    rng_boot = np.random.default_rng(0)                     # same random years for every season
    h = hz[('final', s)]; S15 = h['S']
    same, adjacent, rhos, vh = [], [], [], np.zeros(S15.shape[1])
    for b in range(200):                                    # resample the season-years with replacement
        pick = rng_boot.integers(0, len(S15), len(S15))
        Hb = hazard(S15[pick])[2]; cb = classify(Hb, jenks(Hb))
        same.append(np.mean(cb == h['cls'])); adjacent.append(np.mean(np.abs(cb - h['cls']) <= 1))
        rhos.append(stats.spearmanr(Hb, h['H'])[0]); vh += (cb == 5)
    p_very_high[s] = vh / 200
    years, S = corrected_smdi[('final', s)]                 # extended 2001-2025 record
    H25 = hazard(S[:, in_bd])[2]
    rows.append({'season': SEASON_NAME[s], 'same class %': np.mean(same) * 100, 'same or adjacent %': np.mean(adjacent) * 100,
                 'median rho': np.median(rhos), '5th percentile rho': np.percentile(rhos, 5),
                 'robust Very High %': np.mean(p_very_high[s][h['cls'] == 5] >= 0.5) * 100,
                 'rho with 2001-2025 index': stats.spearmanr(H25, h['H'])[0]})
uncertainty = pd.DataFrame(rows); uncertainty.round(2)

# %%
# Figure: probability of being classed 'Very High' in the bootstrap
fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
prob_norm = BoundaryNorm([0, 0.1, 0.25, 0.5, 0.75, 1.0001], 5)
for j, s in enumerate(SEASONS):
    im = ax[j].imshow(to_map(p_very_high[s]), extent=extent, cmap=class_cmap, norm=prob_norm)
    cb = plt.colorbar(im, ax=ax[j], shrink=0.6, ticks=[0.05, 0.175, 0.375, 0.625, 0.875])
    cb.ax.set_yticklabels(['< 0.10', '0.10-0.25', '0.25-0.50', '0.50-0.75', '>= 0.75'])
    ax[j].set_title(f'{SEASON_NAME[s]}: P(Very High)'); ax[j].set_xlim(88, 93); ax[j].set_ylim(20.5, 26.75)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Independent validation
# References that are **not** used to build the hazard: (A) the drought-vulnerable upazilas of CDMP II (2013), ranked for the Rabi,
# Kharif-I and Kharif-II seasons from BARC drought maps; (B) FAO ASIS historic agricultural drought frequency (1984–2025) and
# (C) seasonal Vegetation Health Index (2001–2015); (D) BBS national rice yields.
# ### 9.1 Upazila boundaries and the upazila-mean Hazard Index

# %%
def rasterize(path, field):
    """Burn each polygon of a GeoJSON file into the 0.05° grid (value = feature number)."""
    source = ogr.Open(path)                                 # keep the file open while its layer is used
    layer = source.GetLayer()
    grid = gdal.GetDriverByName('MEM').Create('', NCOL, NROW, 1, gdal.GDT_Int32)
    grid.SetGeoTransform(GT); grid.SetProjection(PROJ)
    names = {}
    for k, feature in enumerate(layer, start=1):
        names[k] = feature.GetField(field)
        tmp = ogr.GetDriverByName('MEM').CreateDataSource(''); tl = tmp.CreateLayer('t', layer.GetSpatialRef())
        tf = ogr.Feature(tl.GetLayerDefn()); tf.SetGeometry(feature.GetGeometryRef().Clone()); tl.CreateFeature(tf)
        gdal.RasterizeLayer(grid, [1], tl, burn_values=[k])
    return grid.ReadAsArray(), names


upz_grid, upz_names = rasterize(os.path.join(VAL, 'geoBoundaries-BGD-ADM3_simplified.geojson'), 'shapeName')
dis_grid, dis_names = rasterize(os.path.join(VAL, 'geoBoundaries-BGD-ADM2_simplified.geojson'), 'shapeName')
upz = []
for k, name in upz_names.items():
    inside = upz_grid == k
    if inside.sum() == 0:
        continue
    row = {'uid': k, 'upazila': name, 'district': dis_names.get(np.bincount(dis_grid[inside]).argmax(), '')}
    for label in ['final', 'initial']:
        for s in SEASONS:
            row[f'H_{label}_{s}'] = np.nanmean(to_map(hz[(label, s)]['H'])[inside])
    upz.append(row)
upz = pd.DataFrame(upz)
print(len(upz), 'upazilas on the grid')
upz.head()

# %% [markdown]
# ### 9.2 CDMP II (2013) drought-vulnerable upazilas
# The report's PDF uses a re-encoded font; the characters are mapped back and every table cell is assigned to its column by position.

# %%
import pymupdf

# character map of the report's font (derived from known words in the report)
known = [("ĞŶƚĞƌĨŽƌŶǀŝƌŽŶŵĞŶƚĂůĂŶĚ'ĞŽŐƌĂƉŚŝĐ/ŶĨŽƌŵĂƟŽŶ^ĞƌǀŝĐĞƐ", "enterfornvironmentalandGeographicInformaŧonServices"),
         ("DŝŶŝƐƚƌǇŽĨŝƐĂƐƚĞƌDĂŶĂŐĞŵĞŶƚĂŶĚZĞůŝĞĨ", "MinistryofisasterManagementandRelief"), ("ϬϭϮϯϰϱϲϳϴϵ", "0123456789")]
charmap = {a: b for enc, txt in known for a, b in zip(enc, txt)}
charmap.update({'Ŭ': 'k', 'ǆ': 'x', 'ǌ': 'z', 'Ƌ': 'q', 'ũ': 'j', 'Ͳ': '-', 'ī': 'ff', 'Į': 'fi', 'Ō': 'ft', 'Ɵ': 'ti', 'Ƶ': 'u'})
decode = lambda s: ''.join(charmap.get(ch, ch) for ch in s).replace('W', 't') if re.search(r'[A-Za-z]W', s) else ''.join(charmap.get(ch, ch) for ch in s)

doc = pymupdf.open(os.path.join(VAL, 'undp_2013_drought_report.pdf'))
first = next(i for i, page in enumerate(doc) if 'Table A-1' in page.get_text())
records = []
for i in range(first, len(doc)):
    text = doc[i].get_text()
    if i > first and 'ANNEXURE' in text.replace(' ', '').upper() and 'Table A' not in text:
        break
    words = doc[i].get_text('words')                         # (x0, y0, x1, y1, word, ...)
    centre = lambda w: (w[0] + w[2]) / 2
    if i == first:                                          # column positions from the table header
        head = {w[4]: centre(w) for w in words if w[4] in ('Rabi', 'Kharif-I', 'Kharif-II', 'Combined')}
        sev_x = max(centre(w) for w in words if w[4] in ('SeveriWy', 'Severity'))
        columns = {'rabi': head['Rabi'], 'k1': head['Kharif-I'], 'k2': head['Kharif-II'], 'combined': head['Combined'], 'severity_rank': sev_x}
    lines = {}
    for w in words:
        lines.setdefault(round(w[1] / 3), []).append(w)
    for _, ws in sorted(lines.items()):
        numbers = [(centre(w), int(w[4])) for w in ws if re.fullmatch(r'\d+', w[4])]
        names = [decode(w[4]) for w in sorted(ws, key=lambda w: w[0]) if not re.fullmatch(r'\d+', w[4]) and centre(w) < columns['rabi'] - 25]
        if len(numbers) < 2 or len(names) < 2:
            continue
        rec = {'district': names[0], 'upazila': ' '.join(names[1:])}
        for x, v in numbers:
            rec[min(columns, key=lambda c: abs(columns[c] - x))] = v
        records.append(rec)
cdmp = pd.DataFrame(records)
print(len(cdmp), 'upazilas read; with a rank for Rabi / Kharif-I / Kharif-II:', cdmp.rabi.notna().sum(), cdmp.k1.notna().sum(), cdmp.k2.notna().sum())
cdmp.head(8)

# %%
# Match the CDMP names to the BBS upazila boundaries (fuzzy matching within the district)
def norm(x):
    return re.sub(r'[^a-z]', '', str(x).lower().replace('sadar', '').replace('upazila', ''))


alias = {'chittagong': 'chattogram', 'bogra': 'bogura', 'jessore': 'jashore', 'barisal': 'barishal', 'comilla': 'cumilla',
         'nawabganj': 'chapainawabganj'}
district_keys = {norm(d): d for d in upz.district.unique()}
inverse_alias = {alias.get(k, k): k for k in district_keys}


def match_district(d):
    k = alias.get(norm(d), norm(d))
    for cand in [k, 'd' + k[1:] if k.startswith('m') else k]:                     # font turns some D into M
        hit = difflib.get_close_matches(cand, list(district_keys) + list(inverse_alias), n=1, cutoff=0.6)
        if hit:
            return district_keys.get(hit[0]) or district_keys.get(inverse_alias.get(hit[0], hit[0]))
    return None


def match_upazila(r):
    d = match_district(r.district)
    pool = upz[upz.district == d] if d else upz
    names = {norm(n): u for n, u in zip(pool.upazila, pool.uid)}
    k = norm(r.upazila) or (norm(d) if d else '')
    for cand in [k] + (['d' + k[1:]] if k.startswith('m') else []):
        hit = difflib.get_close_matches(cand, list(names), n=1, cutoff=0.7)
        if hit:
            return names[hit[0]]
    return None


cdmp['uid'] = [match_upazila(r) for r in cdmp.itertuples()]
cdmp = cdmp.dropna(subset=['uid']).drop_duplicates('uid')
print('matched:', len(cdmp), 'upazilas')

# %%
# AUC: probability that a listed upazila has a higher value than a non-listed one (0.5 = no agreement)
def auc(listed, other):
    u = stats.mannwhitneyu(listed, other, alternative='greater')
    return u.statistic / (len(listed) * len(other)), u.pvalue


# absolute dryness for comparison: mean seasonal CHIRPS rainfall 2001-2015 per upazila
P15 = P[(P_year >= START) & (P_year <= END)]; M15 = P_month[(P_year >= START) & (P_year <= END)]
cdmp_column = {'pre': 'k1', 'mon': 'k2', 'post': 'rabi'}
cdmp_name = {'pre': 'Kharif-I', 'mon': 'Kharif-II', 'post': 'Rabi'}
rows = []
for s in SEASONS:
    seasonal_rain = np.nanmean(P15[np.isin(M15, SEASON_MONTHS[s])], axis=0) * len(SEASON_MONTHS[s])
    upz[f'rain_{s}'] = [np.nanmean(seasonal_rain[upz_grid == k]) for k in upz.uid]
    listed = upz.uid.isin(cdmp[cdmp[cdmp_column[s]].notna()].uid)
    a_final = auc(upz[f'H_final_{s}'][listed].dropna(), upz[f'H_final_{s}'][~listed].dropna())
    a_init = auc(upz[f'H_initial_{s}'][listed].dropna(), upz[f'H_initial_{s}'][~listed].dropna())
    a_rain = auc(-upz[f'rain_{s}'][listed].dropna(), -upz[f'rain_{s}'][~listed].dropna())
    rows.append({'season': SEASON_NAME[s], 'CDMP season': cdmp_name[s], 'listed upazilas': int(listed.sum()),
                 'AUC hazard (final)': a_final[0], 'p': a_final[1], 'AUC hazard (18 predictors)': a_init[0],
                 'AUC low seasonal rainfall': a_rain[0]})
validation_cdmp = pd.DataFrame(rows); validation_cdmp.round(3)

# %% [markdown]
# The hazard does not identify the officially listed drought-prone upazilas, whereas low absolute rainfall does: the official list
# describes chronic dryness, the standardized SMDI describes departures from each location's own normal.
# ### 9.3 FAO ASIS (satellite Vegetation Health Index) and BBS rice yields
# The ASIS values were sampled from FAO's public map service at 0.1° and 0.2° points (code in `fao_asis.py`, `07_fetch_validation_data.py`).
# ASIS season 1 (≈ Feb–May, Boro) is compared with the pre-monsoon and season 2 (≈ Aug–Nov, Aman) with the monsoon and post-monsoon seasons.

# %%
asis_freq = pd.read_csv(os.path.join(VAL, 'asis_hdf.csv'))
asis_vhi = pd.read_csv(os.path.join(VAL, 'asis_mvhi.csv'))
asis_season = {'pre': 'GS1', 'mon': 'GS2', 'post': 'GS2'}
pixel_index = {(r, c): i for i, (r, c) in enumerate(zip(rows_, cols_))}     # position of each land pixel

rows, yearly = [], []
for s in SEASONS:
    H = to_map(hz[('final', s)]['H'])
    # (B) historic drought frequency vs the hazard (3 x 3 pixel window around each point)
    near = np.array([np.nanmean(H[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]) for r, c in zip(asis_freq.row, asis_freq.col)])
    rho = {}
    for level in ['AL30', 'AL50']:
        v = asis_freq[f'hdf_{asis_season[s]}_{level}'].where(lambda x: x <= 100).values
        ok = np.isfinite(v) & np.isfinite(near)
        rho[level] = stats.spearmanr(near[ok], v[ok])[0]
    # (C) seasonal VHI by year vs the seasonal SMDI, national means over the 0.2° points
    years, S = corrected_smdi[('final', s)]
    k = [pixel_index.get((r, c)) for r, c in zip(asis_vhi.row, asis_vhi.col)]
    ok = np.array([x is not None for x in k])               # ASIS points that fall on a land pixel
    point_pixels = [x for x in k if x is not None]
    sm_y, vhi_y, obs_y = [], [], []
    for i, y in enumerate(years):
        if 2001 <= y <= 2015:
            v = asis_vhi[f'vhi_{asis_season[s]}_{y}'].where(lambda x: (x >= 0) & (x <= 1)).values[ok]
            sm_y.append(np.nanmean(S[i, point_pixels]))
            vhi_y.append(np.nanmean(v)); obs_y.append(data[(data.season == s) & (data.season_year == y)].smdi.mean())
            yearly.append({'season': s, 'year': y, 'model SMDI': sm_y[-1], 'POWER SMDI': obs_y[-1], 'VHI': vhi_y[-1]})
    rows.append({'season': SEASON_NAME[s], 'ASIS season': asis_season[s], 'rho ASIS freq 30%': rho['AL30'], 'rho ASIS freq 50%': rho['AL50'],
                 'r yearly VHI (model)': stats.pearsonr(sm_y, vhi_y)[0], 'p': stats.pearsonr(sm_y, vhi_y)[1],
                 'r yearly VHI (POWER SMDI)': stats.pearsonr(obs_y, vhi_y)[0]})
yearly = pd.DataFrame(yearly)
validation_asis = pd.DataFrame(rows); validation_asis.round(3)

# %%
# (D) BBS national rice yields: deviation (%) from the linear trend, 2000-01 to 2014-15
page = pymupdf.open(os.path.join(VAL, 'bbs_rice_sdg.pdf'))[0].get_text().split('\n')
tokens = [t.strip() for t in page if t.strip()]
rice = []
for i, t in enumerate(tokens):
    if re.fullmatch(r'\d{4}-\d{2}', t):
        v = [float(x) for x in tokens[i + 1:i + 10]]
        rice.append({'year': int(t[:4]), 'aus': v[6], 'aman': v[7], 'boro': v[8]})        # yields (t/ha)
rice = pd.DataFrame(rice).query('2000 <= year <= 2014').set_index('year')
for crop in ['aus', 'aman', 'boro']:
    trend = np.polyval(np.polyfit(rice.index, rice[crop], 1), rice.index)
    rice[crop + '_anomaly'] = (rice[crop] - trend) / trend * 100
links = [('aus_anomaly', 'pre', 0, 'Aus vs pre-monsoon SMDI'), ('aman_anomaly', 'mon', 0, 'Aman vs monsoon SMDI'),
         ('aman_anomaly', 'post', 0, 'Aman vs post-monsoon SMDI'), ('boro_anomaly', 'pre', 1, 'Boro vs pre-monsoon SMDI of the harvest year')]
rows = []
for col, s, lag_, label in links:
    y_ = yearly[yearly.season == s].set_index('year')
    joined = rice[[col]].set_index(rice.index + lag_).join(y_, how='inner')
    r_, p_ = stats.pearsonr(joined['model SMDI'], joined[col])
    rows.append({'comparison': label, 'years': len(joined), 'r': r_, 'p': p_})
pd.DataFrame(rows).round(3)

# %%
# Figure: national-mean seasonal SMDI and ASIS VHI, 2001-2015
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for j, s in enumerate(SEASONS):
    d = yearly[yearly.season == s]; ax2 = ax[j].twinx()
    ax[j].plot(d.year, d['model SMDI'], 's-', color='#d95f02', label='downscaled SMDI')
    ax[j].plot(d.year, d['POWER SMDI'], 'o--', color='0.4', label='NASA POWER SMDI')
    ax2.plot(d.year, d.VHI * 100, '^-', color='#1b9e77', label='FAO ASIS VHI')
    ax[j].set_title(f'{SEASON_NAME[s]} (ASIS {asis_season[s]})'); ax[j].set_ylabel('SMDI'); ax2.set_ylabel('VHI')
    if j == 0:
        h1, l1 = ax[j].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax[j].legend(h1 + h2, l1 + l2, fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 10. Exposure and vulnerability (second objective)
# Eight indicators for the 544 upazilas (BBS boundaries, the units of the 2011 census). Gridded data are summed on a fine 0.002° grid (≈200 m).
#
# | Indicator | Component | Source |
# |---|---|---|
# | Cropland share | Exposure | ESA WorldCover 2020 (10 m, class 40), read at ≈80 m from the public cloud copy |
# | Agricultural population density | Exposure | Census 2011: persons employed in agriculture per km² (U.S. Census Bureau tables) |
# | Rain-fed share of cropland | Exposure | 1 − area equipped for irrigation (FAO GMIA v5) / cropland area |
# | Livestock density | Exposure | FAO GLW 4 (2015), tropical livestock units per km² |
# | Poverty rate | Vulnerability | BBS upazila poverty estimates (2015–16), from INFORM Bangladesh 2022 |
# | Literacy rate (inverted) | Vulnerability | BBS 2021, from INFORM Bangladesh 2022 |
# | Safe water access (inverted) | Vulnerability | Census 2011: households using tap or tube-well water |
# | Female-headed households | Vulnerability | BBS 2021, from INFORM Bangladesh 2022 |

# %%
# Fine grid (0.002 degree) over Bangladesh and the area of every pixel (km2)
RD = os.path.join(ROOT, 'risk_data')
FRES = 0.002; FX0, FX1, FY0, FY1 = 88.0, 92.75, 20.5, 26.75
FNX, FNY = int(round((FX1 - FX0) / FRES)), int(round((FY1 - FY0) / FRES))
FGT = (FX0, FRES, 0, FY1, 0, -FRES)
flat_lat = FY1 - (np.arange(FNY) + 0.5) * FRES
pixel_km2 = (FRES * 111.32) * (FRES * 111.32 * np.cos(np.radians(flat_lat)))[:, None] * np.ones((1, FNX))


def fine_grid(dtype=gdal.GDT_Int32):
    g = gdal.GetDriverByName('MEM').Create('', FNX, FNY, 1, dtype); g.SetGeoTransform(FGT); g.SetProjection(PROJ)
    return g


def rasterize_fine(path, field):
    """Polygon number of every fine-grid pixel."""
    source = ogr.Open(path); layer = source.GetLayer(); g = fine_grid(); names = {}
    for k, feature in enumerate(layer, start=1):
        names[k] = feature.GetField(field)
        tmp = ogr.GetDriverByName('MEM').CreateDataSource(''); tl = tmp.CreateLayer('t', layer.GetSpatialRef())
        tf = ogr.Feature(tl.GetLayerDefn()); tf.SetGeometry(feature.GetGeometryRef().Clone()); tl.CreateFeature(tf)
        gdal.RasterizeLayer(g, [1], tl, burn_values=[k])
    return g.ReadAsArray(), names


def to_fine(source, resample='near', nodata=None):
    """Reproject / resample any raster to the fine grid."""
    opts = dict(outputBounds=(FX0, FY0, FX1, FY1), xRes=FRES, yRes=FRES, dstSRS='EPSG:4326', resampleAlg=resample,
                outputType=gdal.GDT_Float32, format='MEM', multithread=True)
    if nodata is not None:
        opts['srcNodata'] = nodata
    return gdal.Warp('', source, **opts).ReadAsArray().astype(float)


fine_upz, fine_upz_names = rasterize_fine(os.path.join(VAL, 'geoBoundaries-BGD-ADM3_simplified.geojson'), 'shapeName')
fine_dis, fine_dis_names = rasterize_fine(os.path.join(VAL, 'geoBoundaries-BGD-ADM2_simplified.geojson'), 'shapeName')
uids = np.arange(1, len(fine_upz_names) + 1)
upz_sum = lambda a: np.bincount(fine_upz.ravel(), weights=np.nan_to_num(a).ravel(), minlength=len(uids) + 1)[1:]   # sum per upazila
area_km2 = upz_sum(pixel_km2)
print(len(uids), 'upazilas, total area', round(area_km2.sum()), 'km2')

# %%
# Exposure from gridded data: cropland (ESA WorldCover), irrigation (FAO GMIA v5) and livestock (FAO GLW 4)
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR'); gdal.SetConfigOption('GDAL_HTTP_USERAGENT', 'Mozilla/5.0')
tiles = ['N18E090', 'N21E087', 'N21E090', 'N24E087', 'N24E090']           # 3 x 3 degree tiles covering Bangladesh
urls = [f'/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_{t}_Map.tif' for t in tiles]
wc_cache = os.path.join(RD, 'worldcover_2020_0.002deg.tif')            # local copy after the first (slow) download
for attempt in range(3):
    try:
        if not os.path.exists(wc_cache):
            gdal.Warp(wc_cache, gdal.BuildVRT('/vsimem/wc.vrt', urls), outputBounds=(FX0, FY0, FX1, FY1), xRes=FRES, yRes=FRES,
                      resampleAlg='mode', overviewLevel='AUTO', multithread=True, creationOptions=['COMPRESS=DEFLATE'])
        worldcover = gdal.Open(wc_cache).ReadAsArray()
        break
    except RuntimeError as err:                                            # network error: delete the partial file and retry
        print('download failed, retrying:', str(err)[:80])
        if os.path.exists(wc_cache):
            os.remove(wc_cache)
cropland_km2 = upz_sum((worldcover == 40) * pixel_km2)                    # class 40 = cropland

gmia = to_fine(gdal.Translate('', os.path.join(RD, 'gmia', 'gmia_v5_aei_pct.asc'), format='MEM', outputSRS='EPSG:4326'), nodata=-9)
irrigated_km2 = upz_sum(np.clip(gmia, 0, 100) / 100 * pixel_km2)          # area equipped for irrigation

cell_area = gdal.Open(os.path.join(RD, 'glw4', 'areakm.tif')).ReadAsArray().astype(float)
tlu_per_km2 = 0
for species, tlu in [('cattle', 0.5), ('buffaloes', 0.5), ('goats', 0.1), ('sheep', 0.1)]:      # FAO (2011) livestock units, South Asia
    src = gdal.Open(os.path.join(RD, 'glw4', f'{species}_2015_Da.tif'))
    heads = src.GetRasterBand(1).ReadAsArray().astype(float)
    heads[(heads < 0) | (heads == src.GetRasterBand(1).GetNoDataValue())] = 0
    density = gdal.GetDriverByName('MEM').CreateCopy('', src)
    density.GetRasterBand(1).WriteArray(np.where(cell_area > 0, heads / cell_area, 0))   # animals per km2
    tlu_per_km2 = tlu_per_km2 + tlu * to_fine(density)
tlu_total = upz_sum(tlu_per_km2 * pixel_km2)

ind = pd.DataFrame({'uid': uids, 'upazila': [fine_upz_names[k] for k in uids], 'area_km2': area_km2,
                    'cropland_km2': cropland_km2, 'irrigated_km2': irrigated_km2, 'tlu': tlu_total})
ind['district'] = [fine_dis_names.get(np.bincount(fine_dis[fine_upz == k]).argmax(), '') if (fine_upz == k).any() else '' for k in uids]
ind['E_cropland_share'] = ind.cropland_km2 / ind.area_km2
ind['E_rainfed_share'] = 1 - np.clip(ind.irrigated_km2 / ind.cropland_km2.replace(0, np.nan), 0, 1)
ind['E_livestock_tlu_km2'] = ind.tlu / ind.area_km2
print('cropland', round(cropland_km2.sum()), 'km2 | irrigated', round(irrigated_km2.sum()), 'km2 | livestock units', round(tlu_total.sum()))

# %%
# Census 2011 and INFORM tables: matched to the upazilas by district and upazila name
import unicodedata


def norm_name(x):
    """Plain lower-case name without accents, brackets, spaces and the words sadar / upazila / thana (word order ignored)."""
    x = unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode()
    x = re.sub(r'\(.*?\)', ' ', x).lower().replace('sadar', '').replace('upazila', '').replace('thana', '')
    return ''.join(sorted(re.sub(r'[^a-z ]', '', x).split()))


district_alias = {'chittagong': 'chattogram', 'bogra': 'bogura', 'jessore': 'jashore', 'barisal': 'barishal', 'comilla': 'cumilla',
                  'nawabganj': 'chapainawabganj', 'chapainababganj': 'chapainawabganj', 'maulvibazar': 'moulvibazar', 'netrakona': 'netrakona_',
                  'jhalokati': 'jhalokathi', 'kishoreganj': 'kishorganj', 'jaipurhat': 'joypurhat', 'nator': 'natore',
                  'shariyatpur': 'shariatpur', 'jhalakati': 'jhalokathi', 'khagrachari': 'khagrachhari', 'brahamanbaria': 'brahmanbaria', 'netrokona': 'netrakona_'}
norm_district = lambda x: district_alias.get(norm_name(x), norm_name(x))
special = {('Jessore', 'Kotwali'): 'Jessore Sadar', ('Chandpur', 'Matlab Dakshin'): 'Matlab', ('Gopalganj', 'Tungi Para'): 'Tungipara'}


def match_rows(table, dcol, ucol, census=True):
    """Row of `table` for every upazila of `ind` (None if not found)."""
    t = table.copy(); t['_d'] = t[dcol].map(norm_district); t['_u'] = t[ucol].map(norm_name)
    found = []
    for r in ind.itertuples():
        dist = difflib.get_close_matches(norm_district(r.district), t._d.unique().tolist(), n=1, cutoff=0.75)
        pool = t[t._d == dist[0]] if dist else t.iloc[:0]
        name = special.get((r.district, r.upazila), r.upazila) if (census or r.upazila == 'Tungi Para') else r.upazila
        key = norm_name(name) or norm_district(r.district)
        hit = difflib.get_close_matches(key, pool._u.tolist(), n=1, cutoff=0.72)
        if not hit and 'sadar' in name.lower():
            hit = difflib.get_close_matches(norm_district(r.district), pool._u.tolist(), n=1, cutoff=0.6)
        found.append(pool[pool._u == hit[0]].index[0] if hit else None)
    print(f'matched {sum(x is not None for x in found)} of {len(ind)} upazilas')
    return found


census = pd.ExcelFile(os.path.join(RD, 'bangladesh_uscb_202107.xlsx'))
economy = census.parse('Economy').iloc[1:]; economy = economy[economy.ADM_LEVEL == 3].reset_index(drop=True)
housing = census.parse('Housing').iloc[1:]; housing = housing[housing.ADM_LEVEL == 3].reset_index(drop=True)
m_eco, m_hou = match_rows(economy, 'ADM2_NAME', 'ADM3_NAME'), match_rows(housing, 'ADM2_NAME', 'ADM3_NAME')
ind['E_agri_pop_density'] = [float(economy.loc[i, 'OCP_AGT']) for i in m_eco] / ind.area_km2
ind['safe_water_2011'] = [100 * (float(housing.loc[i, 'UTL_WTAP']) + float(housing.loc[i, 'UTL_WTUB'])) / float(housing.loc[i, 'UTL_WTTL']) for i in m_hou]

inform = pd.read_excel(os.path.join(RD, 'inform_bgd_2022_admin3.xlsx'), sheet_name='Indicator Data', header=1)
inform = inform[inform.iloc[:, 3].notna()].iloc[1:].reset_index(drop=True); inform.columns = [str(c).strip() for c in inform.columns]
inform_risk = pd.read_excel(os.path.join(RD, 'inform_bgd_2022_admin3.xlsx'), sheet_name='INFORM Upazila', header=1)
inform_risk.columns = [str(c).strip() for c in inform_risk.columns]
inform_risk = inform_risk[inform_risk['P-Code'].astype(str).str.fullmatch(r'\d+')]
inform = inform.merge(inform_risk[['P-Code', 'Drought Risk']], on='P-Code', how='left')
m_inf = match_rows(inform, [c for c in inform if c.startswith('ADMIN LEVEL-2')][0], [c for c in inform if c.startswith('ADMIN LEVEL -3')][0], census=False)
for col, name in [('poverty', 'Poor People'), ('literacy', 'Adult Literacy Rate'), ('female_headed', 'Women Headed Households'),
                  ('inform_drought_risk', 'Drought Risk')]:
    ind[col] = [pd.to_numeric(inform.loc[i, name], errors='coerce') for i in m_inf]

# missing values: no cropland -> no rain-fed cropland; one missing literacy value -> district median
ind.loc[ind.cropland_km2 < 1, 'E_rainfed_share'] = 0.0
for col in ['E_rainfed_share', 'literacy']:
    ind[col] = ind[col].fillna(ind.groupby('district')[col].transform('median'))
EXPOSURE = {'E_cropland_share': 'Cropland share', 'E_agri_pop_density': 'Agricultural population density',
            'E_rainfed_share': 'Rain-fed share of cropland', 'E_livestock_tlu_km2': 'Livestock density (TLU/km2)'}
VULNERABILITY = {'poverty': 'Poverty rate', 'literacy': 'Literacy rate (inverted)', 'safe_water_2011': 'Safe water access (inverted)',
                 'female_headed': 'Female-headed households'}
ind.to_csv(os.path.join(OUT, 'upazila_indicators.csv'), index=False)
ind[list(EXPOSURE) + list(VULNERABILITY)].describe().round(2)

# %%
# Normalisation (0-1, higher = more exposure / vulnerability), indices and statistical screening
INVERTED = {'literacy', 'safe_water_2011'}
norm_ind = pd.DataFrame({c: (1 - minmax(ind[c].values) if c in INVERTED else minmax(ind[c].values)) for c in list(EXPOSURE) + list(VULNERABILITY)})
ind['E'] = norm_ind[list(EXPOSURE)].mean(axis=1)                       # Exposure Index (equal weights)
ind['V'] = norm_ind[list(VULNERABILITY)].mean(axis=1)                  # Vulnerability Index (equal weights)

spearman = norm_ind.rank().corr(); spearman.index = spearman.columns = [{**EXPOSURE, **VULNERABILITY}[c] for c in spearman.columns]


def vif(cols):
    """Variance inflation factor of each indicator within one index."""
    Z = (ind[cols] - ind[cols].mean()) / ind[cols].std(); out = {}
    for c in cols:
        X = np.column_stack([np.ones(len(Z)), Z[[o for o in cols if o != c]].values])
        resid = Z[c].values - X @ np.linalg.lstsq(X, Z[c].values, rcond=None)[0]
        out[{**EXPOSURE, **VULNERABILITY}[c]] = 1 / (resid @ resid / np.sum((Z[c] - Z[c].mean()) ** 2))
    return out


print('VIF:', {k: round(v, 2) for k, v in {**vif(list(EXPOSURE)), **vif(list(VULNERABILITY))}.items()})
print('rank correlation of the Exposure and Vulnerability Indices:', round(stats.spearmanr(ind.E, ind.V)[0], 2))
spearman.round(2)

# %%
# Maps of the Exposure and Vulnerability Index (Jenks classes)
boundary = ogr.Open(os.path.join(VAL, 'geoBoundaries-BGD-ADM3_simplified.geojson')); polygons = {}
for k, feature in enumerate(boundary.GetLayer(), start=1):
    geom = feature.GetGeometryRef()
    parts = [geom.GetGeometryRef(i) for i in range(geom.GetGeometryCount())] if geom.GetGeometryName() == 'MULTIPOLYGON' else [geom]
    polygons[k] = [np.array(pt.GetGeometryRef(0).GetPoints())[:, :2] for pt in parts]


def upazila_map(ax, classes, title, outline=None):
    """Colour every upazila by its class (1-5); optionally outline selected upazilas."""
    for k, rings in polygons.items():
        c = classes[k - 1]
        for xy in rings:
            ax.fill(xy[:, 0], xy[:, 1], color=class_cmap(class_norm(c)), lw=0)
            if outline is not None and outline[k - 1]:
                ax.plot(xy[:, 0], xy[:, 1], color='#08306b', lw=0.9)
    ax.set_aspect('equal'); ax.set_xlim(88, 92.7); ax.set_ylim(20.6, 26.7); ax.set_title(title)


fig, ax = plt.subplots(1, 2, figsize=(11, 6.5))
upazila_map(ax[0], classify(ind.E.values, jenks(ind.E.values)), 'Exposure Index')
upazila_map(ax[1], classify(ind.V.values, jenks(ind.V.values)), 'Vulnerability Index')
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ['#b30000', '#ec7014', '#fe9929', '#fec44f', '#fff7bc']]
ax[1].legend(handles, labels[::-1], loc='lower left', frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 11. Drought risk (second objective)
# Risk = H × E × V, with each component rescaled to 0.1–1; the hazard of an upazila is the mean of the 0.05° Hazard Index over its area.

# %%
# Hazard per upazila: 0.05 deg layers -> fine grid -> mean (and 90th percentile) over each upazila
def hazard_per_upazila(values_on_bd_pixels, statistic='mean'):
    grid = to_map(values_on_bd_pixels)
    src = gdal.GetDriverByName('MEM').Create('', NCOL, NROW, 1, gdal.GDT_Float32); src.SetGeoTransform(GT); src.SetProjection(PROJ)
    src.GetRasterBand(1).WriteArray(np.where(np.isfinite(grid), grid, -9999)); src.GetRasterBand(1).SetNoDataValue(-9999)
    fine = gdal.Warp('', src, outputBounds=(FX0, FY0, FX1, FY1), xRes=FRES, yRes=FRES, resampleAlg='near', format='MEM',
                     srcNodata=-9999, dstNodata=np.nan, outputType=gdal.GDT_Float32).ReadAsArray()
    df = pd.DataFrame({'uid': fine_upz.ravel(), 'v': fine.ravel()}); df = df[(df.uid > 0) & np.isfinite(df.v)]
    s = df.groupby('uid').v.mean() if statistic == 'mean' else df.groupby('uid').v.quantile(0.9)
    out = ind.uid.map(s)
    return out.fillna(out.groupby(ind.district).transform('mean')).values     # tiny upazilas without a hazard pixel


for s in SEASONS:
    ind[f'H_{s}'] = hazard_per_upazila(hz[('final', s)]['H'])
    ind[f'H90_{s}'] = hazard_per_upazila(hz[('final', s)]['H'], 'p90')
    ind[f'H15_{s}'] = hazard_per_upazila(hazard(hz[('final', s)]['S'], threshold=-1.5)[2])       # drought threshold -1.5


def rescale(x, low=0.1):
    return low + (1 - low) * minmax(np.asarray(x, float))


def risk_index(H, E, V, low=0.1, rule='product'):
    if rule == 'product':
        return minmax(rescale(H, low) * rescale(E, low) * rescale(V, low))
    return minmax((minmax(H) + minmax(E) + minmax(V)) / 3)


rows = []
for s in SEASONS:
    ind[f'R_{s}'] = risk_index(ind[f'H_{s}'], ind.E, ind.V)
    ind[f'class_{s}'] = classify(ind[f'R_{s}'].values, jenks(ind[f'R_{s}'].values))
    lh, le, lv = np.log(rescale(ind[f'H_{s}'])), np.log(rescale(ind.E)), np.log(rescale(ind.V)); lr = lh + le + lv
    share = {k: np.cov(x, lr)[0, 1] / np.var(lr, ddof=1) * 100 for k, x in [('hazard %', lh), ('exposure %', le), ('vulnerability %', lv)]}
    rows.append({'season': SEASON_NAME[s], **{lab: int(np.sum(ind[f'class_{s}'] == k)) for k, lab in enumerate(labels, start=1)}, **share})
print('Number of upazilas per risk class and share of each component in the spatial variance of log(Risk):')
pd.DataFrame(rows).round(1)

# %%
# Sensitivity of the risk classes and stable hotspots
def entropy_weights(cols):
    X = norm_ind[cols].values + 1e-9; p_ = X / X.sum(0)
    d = 1 - (-(p_ * np.log(p_)).sum(0) / np.log(len(X))); return d / d.sum()


def pca_weights(cols):
    Z = (norm_ind[cols] - norm_ind[cols].mean()) / norm_ind[cols].std()
    loadings = np.linalg.eigh(np.cov(Z.values.T))[1][:, -1] ** 2; return loadings / loadings.sum()


weighted = lambda cols, w: norm_ind[cols].values @ (np.asarray(w) / np.sum(w))
rows = []
for s in SEASONS:
    H, R0 = ind[f'H_{s}'], ind[f'R_{s}'].values; C0 = ind[f'class_{s}'].values
    variants = {'Additive': risk_index(H, ind.E, ind.V, rule='mean'),
                'Entropy weights': risk_index(H, weighted(list(EXPOSURE), entropy_weights(list(EXPOSURE))), weighted(list(VULNERABILITY), entropy_weights(list(VULNERABILITY)))),
                'PCA weights': risk_index(H, weighted(list(EXPOSURE), pca_weights(list(EXPOSURE))), weighted(list(VULNERABILITY), pca_weights(list(VULNERABILITY)))),
                'Lower bound 0.05': risk_index(H, ind.E, ind.V, low=0.05), 'Lower bound 0.25': risk_index(H, ind.E, ind.V, low=0.25),
                'Hazard 90th percentile': risk_index(ind[f'H90_{s}'], ind.E, ind.V), 'Threshold -1.5': risk_index(ind[f'H15_{s}'], ind.E, ind.V)}
    for c in list(EXPOSURE) + list(VULNERABILITY):                       # leave one indicator out
        group = EXPOSURE if c in EXPOSURE else VULNERABILITY
        reduced = norm_ind[[x for x in group if x != c]].mean(axis=1)
        variants['Without ' + {**EXPOSURE, **VULNERABILITY}[c]] = risk_index(H, reduced, ind.V) if c in EXPOSURE else risk_index(H, ind.E, reduced)
    always_high = C0 >= 4
    for name, Rv in variants.items():
        Cv = classify(Rv, jenks(Rv)); always_high &= (Cv >= 4)
        rows.append({'season': SEASON_NAME[s], 'variant': name, 'spearman': stats.spearmanr(R0, Rv)[0],
                     'same or adjacent %': np.mean(np.abs(C0 - Cv) <= 1) * 100, 'Very High retained %': np.mean(Cv[C0 == 5] == 5) * 100})
    ind[f'robust_{s}'] = always_high
    print(f'{SEASON_NAME[s]} stable hotspots:', ', '.join(f'{u} ({d})' for u, d in ind[always_high].sort_values(f'R_{s}', ascending=False)[['upazila', 'district']].values))
sensitivity = pd.DataFrame(rows)
sensitivity.groupby('season')[['spearman', 'same or adjacent %', 'Very High retained %']].agg(['median', 'min']).round(2)

# %%
# Risk maps (stable hotspots outlined)
fig, ax = plt.subplots(1, 3, figsize=(16, 6.5))
for j, s in enumerate(SEASONS):
    upazila_map(ax[j], ind[f'class_{s}'].values, f'{SEASON_NAME[s]} drought risk', outline=ind[f'robust_{s}'].values)
ax[0].legend(handles + [plt.Line2D([], [], color='#08306b')], labels[::-1] + ['stable hotspot'], loc='lower left', frameon=False, fontsize=9)
plt.tight_layout(); plt.show()

# %%
# Comparison with the CDMP II drought-vulnerable upazilas (AUC) and the INFORM drought risk (rank correlation)
rows = []
for s in SEASONS:
    listed = ind.uid.isin(cdmp[cdmp[cdmp_column[s]].notna()].uid)
    for name, x in [('Risk Index', ind[f'R_{s}']), ('Hazard', ind[f'H_{s}']), ('Exposure', ind.E), ('Vulnerability', ind.V)]:
        a, p_ = auc(x[listed], x[~listed])
        rows.append({'season': SEASON_NAME[s], 'component': name, 'AUC vs CDMP list': a, 'p': p_,
                     'rho with INFORM drought risk': stats.spearmanr(x, ind.inform_drought_risk, nan_policy='omit')[0]})
ind.to_csv(os.path.join(OUT, 'risk_upazila.csv'), index=False)
pd.DataFrame(rows).round(3)

# %% [markdown]
# ## 12. Hazard at upazila level and final hazard validation
# The upazila means of the Hazard Index (Section 11) are classified with Jenks breaks of the upazila values (Table 15). The hazard is then
# compared with the FAO ASIS drought frequency averaged per upazila and with the INFORM drought exposure (Table 14).

# %%
inform_exp = pd.read_excel(os.path.join(RD, 'inform_bgd_2022_admin3.xlsx'), sheet_name='Indicator Data', header=1)
inform_exp = inform_exp[inform_exp.iloc[:, 3].notna()].iloc[1:].reset_index(drop=True)
inform_exp.columns = [str(c).strip() for c in inform_exp.columns]
for col, name in [('inform_drought_kharif', 'Physical Exposure to Extensive Drought- Kharip (relative)'),
                  ('inform_drought_rabi', 'Physical Exposure to Extensive Drought-Rabi  (relative)')]:
    ind[col] = [pd.to_numeric(inform_exp.loc[i, name], errors='coerce') if i is not None else np.nan for i in m_inf]

rows = []
for s in SEASONS:
    ind[f'Hclass_{s}'] = classify(ind[f'H_{s}'].values, jenks(ind[f'H_{s}'].values))
    rows.append({'season': SEASON_NAME[s], **{lab: int(np.sum(ind[f'Hclass_{s}'] == k)) for k, lab in enumerate(labels, start=1)},
                 'rho mean vs P90': stats.spearmanr(ind[f'H_{s}'], ind[f'H90_{s}'])[0]})
print('Hazard Index classes at upazila level (number of upazilas):')
pd.DataFrame(rows).round(2)

# %%
# ASIS frequency per upazila: mean of the ASIS sample points that fall inside each upazila (fine grid)
fr = ((asis_freq.lat - FY1) / -FRES).astype(int).clip(0, FNY - 1); fc = ((asis_freq.lon - FX0) / FRES).astype(int).clip(0, FNX - 1)
asis_freq['uid'] = fine_upz[fr, fc]
hdf_cols = [c for c in asis_freq if c.startswith('hdf_')]
asis_clean = asis_freq.copy(); asis_clean[hdf_cols] = asis_clean[hdf_cols].where(asis_clean[hdf_cols] <= 100)   # codes above 100 = no data
asis_upz = asis_clean[asis_clean.uid > 0].groupby('uid')[hdf_cols].mean()
GS = {'pre': 'GS1', 'mon': 'GS2', 'post': 'GS2'}; INF = {'pre': 'inform_drought_kharif', 'mon': 'inform_drought_kharif', 'post': 'inform_drought_rabi'}
rows = []
for s in SEASONS:
    j = ind.set_index('uid')[[f'H_{s}', INF[s], f'R_{s}', 'inform_drought_risk']].join(asis_upz)
    rec = {'season': SEASON_NAME[s]}
    for level in ['AL30', 'AL50']:
        x = j[[f'H_{s}', f'hdf_{GS[s]}_{level}']].dropna()
        rec[f'rho ASIS {level[2:]}%, upazilas'] = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])[0]; rec['n'] = len(x)
    x = j[[f'H_{s}', INF[s]]].dropna(); rec['rho INFORM exposure'] = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])[0]
    x = j[[f'R_{s}', 'inform_drought_risk']].dropna(); rec['rho Risk vs INFORM risk'] = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])[0]
    rows.append(rec)
validation_upz = pd.DataFrame(rows); validation_upz.round(3)

# %% [markdown]
# ### 12.1 BMD station soil moisture (Section 5.5.7, Figure 15)
# Monthly soil moisture (0–50 cm) of the BMD agro-meteorological stations, organized from the raw BMD files (`16_organize_bmd_soil_moisture.py`).
# A station SMDI is calculated with the same formula as the NASA POWER SMDI and a 2003–2015 baseline, averaged per season and compared
# with the downscaled SMDI of the pixel that contains the station.

# %%
SM = os.path.join(ROOT, 'soil_moisture_organized')
bmd = pd.read_csv(os.path.join(SM, 'bmd_soil_moisture_monthly.csv')).dropna(subset=['sm_0_50cm'])
stations = pd.read_csv(os.path.join(SM, 'bmd_stations.csv'))
bmd['t'] = bmd.year * 12 + bmd.month - 1


def station_smdi(g):
    """SMDI of one station (Narasimhan & Srinivasan, 2005); the recursion restarts after a missing month."""
    g = g.sort_values('t').copy()
    clim = g[(g.year >= 2003) & (g.year <= 2015)].groupby('month').sm_0_50cm.agg(['median', 'min', 'max', 'count'])
    g = g.join(clim, on='month')
    sd = np.where(g.sm_0_50cm <= g['median'], (g.sm_0_50cm - g['median']) / (g['median'] - g['min']).replace(0, np.nan),
                  (g.sm_0_50cm - g['median']) / (g['max'] - g['median']).replace(0, np.nan)) * 100
    out, prev, prev_t = [], None, None
    for t, v, n in zip(g.t, sd, g['count']):
        if not n >= 5 or np.isnan(v):
            out.append(np.nan); prev = None; continue
        prev = v / 50 if (prev is None or t - prev_t != 1) else 0.5 * prev + v / 50
        prev_t = t; out.append(prev)
    g['smdi'] = out
    return g


bmd = pd.concat([station_smdi(g) for _, g in bmd.groupby('station')])
month_season = {m: s for s in SEASONS for m in SEASON_MONTHS[s]}
bmd['season'] = bmd.month.map(month_season); bmd['season_year'] = np.where(bmd.month <= 2, bmd.year - 1, bmd.year)
st_season = bmd.dropna(subset=['smdi']).groupby(['station', 'season', 'season_year']).smdi.agg(['mean', 'size']).reset_index()
st_season = st_season[st_season['size'] >= 2]

pairs = []
for _, st in stations.iterrows():
    r, c = int((st.lat_approx - GT[3]) / GT[5]), int((st.lon_approx - GT[0]) / GT[1])
    k = pixel_index.get((r, c))
    if k is None:
        continue
    for q in st_season[st_season.station == st.station].itertuples():
        years, S = corrected_smdi[('final', q.season)]
        j = np.where(np.asarray(years) == q.season_year)[0]
        if len(j):
            pairs.append({'station': st.station, 'season': q.season, 'season_year': q.season_year, 'station SMDI': q.mean,
                          'downscaled SMDI': S[j[0], k]})
pairs = pd.DataFrame(pairs)
rows = []
for period, (y0, y1) in {'2003-2015': (2003, 2015), '2016-2024': (2016, 2024)}.items():
    for s in SEASONS + ['all']:
        d = pairs[(pairs.season_year >= y0) & (pairs.season_year <= y1)]
        d = d if s == 'all' else d[d.season == s]
        rho, p_ = stats.spearmanr(d['station SMDI'], d['downscaled SMDI'])
        dry = d[d['station SMDI'] <= -1]
        rows.append({'period': period, 'season': SEASON_NAME.get(s, 'All seasons'), 'n': len(d), 'rho': rho, 'p': p_,
                     'station droughts with negative model SMDI %': (dry['downscaled SMDI'] < 0).mean() * 100})
validation_bmd = pd.DataFrame(rows); validation_bmd.round(3)

# %%
# The shift after 2015: station soil moisture against NASA POWER root-zone wetness of the nearest cell (in standard deviations)
power = pd.read_csv(os.path.join(ROOT, 'SMDI_with_cellid.csv'))
cell_xy = power.groupby('cell_id')[['lat', 'lon']].first()
rows = []
for _, st in stations.iterrows():
    g = bmd[bmd.station == st.station]
    if (g.year <= 2015).sum() < 60 or (g.year >= 2016).sum() < 40:
        continue
    cid = ((cell_xy.lat - st.lat_approx) ** 2 + (cell_xy.lon - st.lon_approx) ** 2).idxmin()
    w = power[power.cell_id == cid]
    anomaly_sd = lambda x, m: (x - x.groupby(m).transform('mean')).std()
    rows.append({'station': st.station,
                 'BMD shift (SD)': (g[g.year >= 2016].sm_0_50cm.mean() - g[g.year <= 2015].sm_0_50cm.mean()) / anomaly_sd(g.sm_0_50cm, g.month),
                 'NASA POWER shift (SD)': (w[w.year >= 2016].gwetroot.mean() - w[(w.year >= 2003) & (w.year <= 2015)].gwetroot.mean()) / anomaly_sd(w.gwetroot, w.month)})
shift = pd.DataFrame(rows); shift.round(2)

# %% [markdown]
# ## 13. Priority upazilas (third objective)
# Priority upazila: risk class High or Very High in a season. A component (H, E or V) is dominant if its percentile rank among the 544
# upazilas is 75 or higher. Two or three dominant components = compound; one = hazard-, exposure- or vulnerability-led.
# First priority = priority upazila that is also a stable hotspot (High or Very High in all 14 sensitivity variants).

# %%
TYPES = ['Compound', 'Hazard-led', 'Exposure-led', 'Vulnerability-led', 'No dominant component']
prio = []
for s in SEASONS:
    pct = {k: pd.Series(rescale(v)).rank(pct=True).values for k, v in [('H', ind[f'H_{s}']), ('E', ind.E), ('V', ind.V)]}
    for i in np.where(ind[f'class_{s}'] >= 4)[0]:
        top = [k for k in 'HEV' if pct[k][i] >= 0.75]
        kind = 'Compound' if len(top) >= 2 else ({'H': 'Hazard-led', 'E': 'Exposure-led', 'V': 'Vulnerability-led'}[top[0]] if top else 'No dominant component')
        prio.append({'season': SEASON_NAME[s], 'upazila': ind.upazila[i], 'district': ind.district[i], 'risk class': labels[ind[f'class_{s}'][i] - 1],
                     'first priority': bool(ind[f'robust_{s}'][i]), 'H pct': pct['H'][i] * 100, 'E pct': pct['E'][i] * 100,
                     'V pct': pct['V'][i] * 100, 'type': kind})
prio = pd.DataFrame(prio)
prio.to_csv(os.path.join(OUT, 'priority_upazilas.csv'), index=False)
table20 = prio.groupby(['type', 'season']).size().unstack(fill_value=0).reindex(TYPES, fill_value=0)[[SEASON_NAME[s] for s in SEASONS]]
table20.loc['Total priority upazilas'] = table20.sum()
table20.loc['First priority (stable hotspots)'] = prio.groupby('season')['first priority'].sum().reindex(table20.columns)
table20

# %%
print('First-priority upazilas:')
for s in SEASONS:
    d = prio[(prio.season == SEASON_NAME[s]) & prio['first priority']]
    print(f'  {SEASON_NAME[s]}:', ', '.join(f'{u} ({d_})' for u, d_ in zip(d.upazila, d.district)))

# %% [markdown]
# ## 14. Summary of the main results

# %%
final = loyo_results[loyo_results.model == 'RF, 25 predictors (adopted model)'].set_index('season')
initial = loyo_results[loyo_results.model == 'RF, 18 predictors (initial model)'].set_index('season')
bmd15 = validation_bmd[validation_bmd.period == '2003-2015'].set_index('season')
summary = pd.DataFrame({
    'LOYO R2, initial model (18 predictors)': initial['R2'],
    'LOYO R2, adopted model': final['R2'],
    'LOYO R2, regularized RF, nested-tuned': nested.set_index('season')['R2'],
    'LOYO F1, adopted model': final['F1 (<= -1)'],
    'LOYO F1 after quantile correction': qm_results.set_index('season')['F1 (<= -1)'],
    'cell-wise R2': cellwise.set_index('season')['R2'],
    'bootstrap: same class %': uncertainty.set_index('season')['same class %'],
    'rho vs ASIS frequency (30%, points)': validation_asis.set_index('season')['rho ASIS freq 30%'],
    'rho vs ASIS frequency (30%, upazilas)': validation_upz.set_index('season')['rho ASIS 30%, upazilas'],
    'rho vs BMD station SMDI (2003-2015)': bmd15['rho'],
    'priority upazilas': table20.loc['Total priority upazilas']}).T
summary.to_csv(os.path.join(OUT, 'summary.csv'))
summary.round(3)
