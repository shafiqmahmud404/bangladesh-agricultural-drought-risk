"""Step 11 - Further accuracy experiments (leave-one-year-out, seasonal Random Forest).

Adds candidate predictor groups to the adopted 25-predictor model and tests post-processing:
  R  regional rainfall context: SPI-3, SPI-6 and memory index of rainfall averaged over 1 deg and 2 deg boxes
     around each cell (NASA POWER soil moisture is driven by coarse MERRA-2 rainfall)
  N  national mean SPI-6 / memory index of the month
  V  vegetation/heat anomalies: NDVI and LST standardized per cell and calendar month (+ lag 1)
  T  TerraClimate PET and Tmax anomalies
Post-processing: average of RF and linear regression; quantile mapping fitted inside each training fold
(OOB predictions of the training years -> observed), which is how the hazard maps are corrected.
Writes outputs_v3/accuracy_experiments.csv and outputs_v3/cell_table_extra.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *

tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
cells = pd.read_csv(p('cells.csv'))
years = set(range(2000, END + 1))
P, idx = read_stack('chirps', years)
yrs = np.array([a for a, _ in idx]); mon = np.array([b for _, b in idx]); base = (yrs >= START) & (yrs <= END)
gt, _ = geotransform(); ny, nx = P.shape[1:]
xc = gt[0] + (np.arange(nx) + 0.5) * gt[1]; yc = gt[3] + (np.arange(ny) + 0.5) * gt[5]
X, Y = np.meshgrid(xc, yc)


def box_series(lon, lat, half):
    m = (np.abs(X - lon) <= half) & (np.abs(Y - lat) <= half)
    return np.nanmean(P[:, m], axis=1)


def spi_feats(series, tag):
    out = {}
    for w in [3, 6]:
        acc = pd.Series(series).rolling(w).sum().values
        out[f'{tag}_spi{w}'] = spi_matrix(acc[:, None], mon, base)[:, 0]
    s1 = spi_matrix(series[:, None], mon, base)[:, 0]
    out[f'{tag}_mem70'] = memory_filter(s1, 0.7)
    return out


# national mean rainfall (all land pixels of the grid)
nat = spi_feats(np.nanmean(P.reshape(P.shape[0], -1), axis=1), 'nat')
rows = []
for c in cells.itertuples():
    f = {}
    f.update(spi_feats(box_series(c.lon, c.lat, 0.5), 'r1'))
    f.update(spi_feats(box_series(c.lon, c.lat, 1.0), 'r2'))
    f.update(nat)
    d = pd.DataFrame(f); d['year'] = yrs; d['month'] = mon; d['cell_id'] = c.cell_id
    rows.append(d[d.year >= START])
R = pd.concat(rows)

# MODIS NDVI / LST and TerraClimate PET / Tmax: cell means, standardized per cell and calendar month
_, cmask = cell_index_masks((ny, nx))
anoms = []
for pre, tag in [('ndvi', 'ndvi'), ('lst', 'lst'), ('tc_pet', 'pet'), ('tc_tmmx', 'tmax')]:
    A, ia = read_stack(pre, years)
    if pre == 'lst':
        A[A < -30] = np.nan                       # a few invalid LST values
    ya = np.array([a for a, _ in ia]); ma = np.array([b for _, b in ia])
    for cid, mk in cmask.items():
        s = np.nanmean(A[:, mk], axis=1)
        d = pd.DataFrame(dict(year=ya, month=ma, cell_id=cid, v=s))
        d = d[d.year >= START]
        g = d.groupby('month').v
        d[f'{tag}_z'] = (d.v - g.transform('mean')) / g.transform('std')
        d = d.sort_values(['year', 'month']); d[f'{tag}_z_l1'] = d[f'{tag}_z'].shift(1)
        anoms.append(d.drop(columns='v').set_index(['cell_id', 'year', 'month']))
An = pd.concat(anoms, axis=1).groupby(level=[0, 1, 2]).first().reset_index()
T = tab.merge(R, on=['cell_id', 'year', 'month']).merge(An, on=['cell_id', 'year', 'month'], how='left')
T.to_csv(p('outputs_v3', 'cell_table_extra.csv'), index=False)

F0 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
      'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
B = F0 + ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
GR = ['r1_spi3', 'r1_spi6', 'r1_mem70', 'r2_spi3', 'r2_spi6', 'r2_mem70']
GN = ['nat_spi3', 'nat_spi6', 'nat_mem70']
GV = ['ndvi_z', 'ndvi_z_l1', 'lst_z', 'lst_z_l1']
GT = ['pet_z', 'pet_z_l1', 'tmax_z', 'tmax_z_l1']
SEAS = ['pre', 'mon', 'post']


def rf():
    return RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=10, max_features=0.5,
                                 oob_score=True, n_jobs=-1, random_state=42)


def qmap_fit(pred, obs):
    q = np.linspace(0, 100, 101); return np.percentile(pred, q), np.percentile(obs, q)


def qmap_apply(x, qe, qo):
    y = np.interp(x, qe, qo)
    y = np.where(x < qe[0], qo[0] + (x - qe[0]), y)
    return np.where(x > qe[-1], qo[-1] + (x - qe[-1]), y)


def loyo(feats):
    out = pd.DataFrame(index=T.index, columns=['rf', 'mlr', 'rf_qm', 'ens', 'ens_qm'], dtype=float)
    for s in SEAS:
        d = T[T.season == s]
        for yv in sorted(d.season_year.unique()):
            te = d.index[d.season_year == yv]; tr = d.index[d.season_year != yv]
            imp = SimpleImputer(strategy='median').fit(T.loc[tr, feats])
            Xtr, Xte = imp.transform(T.loc[tr, feats]), imp.transform(T.loc[te, feats]); ytr = T.loc[tr, 'smdi'].values
            m = rf().fit(Xtr, ytr); lr = LinearRegression().fit(Xtr, ytr)
            prf, plr = m.predict(Xte), lr.predict(Xte)
            # quantile mapping learned from the training years only (out-of-bag predictions)
            qe, qo = qmap_fit(m.oob_prediction_, ytr)
            oob_ens = 0.5 * (m.oob_prediction_ + lr.predict(Xtr))
            qe2, qo2 = qmap_fit(oob_ens, ytr)
            out.loc[te, 'rf'] = prf; out.loc[te, 'mlr'] = plr; out.loc[te, 'rf_qm'] = qmap_apply(prf, qe, qo)
            out.loc[te, 'ens'] = 0.5 * (prf + plr); out.loc[te, 'ens_qm'] = qmap_apply(0.5 * (prf + plr), qe2, qo2)
    return out


configs = {'B (adopted, 25)': B, 'B + regional (R)': B + GR, 'B + national (N)': B + GN, 'B + R + N': B + GR + GN,
           'B + vegetation/LST (V)': B + GV, 'B + PET/Tmax (T)': B + GT, 'B + R + N + V + T': B + GR + GN + GV + GT}
res = []
for name, feats in configs.items():
    pr = loyo(feats)
    for col in pr.columns:
        T['pred'] = pr[col]
        for s in SEAS:
            mt = metrics(T[T.season == s]); mt['F1_m2'] = f1(T[T.season == s].smdi.values, T[T.season == s].pred.values, -2)
            mt.update(config=name, output=col, season=s); res.append(mt)
    r = pd.DataFrame(res); r = r[(r.config == name)]
    print(name, '|', ' '.join(f"{o}:" + '/'.join(f"{v:.3f}" for v in r[r.output == o].R2) for o in ['rf', 'ens', 'rf_qm']),
          '| F1 rf/rf_qm:', '/'.join(f"{v:.2f}" for v in r[r.output == 'rf'].F1), '-', '/'.join(f"{v:.2f}" for v in r[r.output == 'rf_qm'].F1), flush=True)
res = pd.DataFrame(res)[['config', 'output', 'season', 'R2', 'R2_season', 'RMSE', 'tail_bias', 'F1', 'F1_m2']]
res.to_csv(p('outputs_v3', 'accuracy_experiments.csv'), index=False)
