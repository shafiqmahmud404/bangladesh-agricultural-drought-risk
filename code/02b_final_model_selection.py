"""Step 2b - Fair comparison of the thesis model and the improved model.

A pooled (all-season) model sees months that are adjacent in time to the withheld season
(e.g. February 2005 when March-May 2005 is withheld). Because SMDI is autocorrelated, the pooled
LOYO here withholds a 6-month buffer on both sides of the test season, so it is at least as
strict as the seasonal LOYO (where the nearest training month is 7-10 months away).

Also: cell-wise (spatial) 5-fold grouped CV for both models, as in Table 9 of the thesis.
Writes outputs_v3/final_model_cv.csv and outputs_v3/loyo_predictions_final.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *

tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
tab['t'] = (tab.year - START) * 12 + tab.month - 1                 # month index
tab['is_pre'] = (tab.season == 'pre').astype(int); tab['is_mon'] = (tab.season == 'mon').astype(int)
F0 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
      'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
MEM = ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
SEAS = ['pre', 'mon', 'post']
BUF = 6


def rf():
    return make_pipeline(SimpleImputer(strategy='median'),
                         RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=10,
                                               max_features=0.5, n_jobs=-1, random_state=42))


RF_FINAL = dict(max_depth=8, min_samples_leaf=30, max_features=0.33)     # regularized forest, tested (steps 11b/11c), not adopted
RF_INIT = dict(max_depth=12, min_samples_leaf=10, max_features=0.5)      # settings of the adopted model


def rf_final():
    return make_pipeline(SimpleImputer(strategy='median'),
                         RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42, **RF_FINAL))


def mlr():
    return make_pipeline(SimpleImputer(strategy='median'), LinearRegression())


def loyo(model_fn, feats, pooled):
    pred = pd.Series(np.nan, index=tab.index)
    for s in SEAS:
        ds = tab[tab.season == s]
        for yv in sorted(ds.season_year.unique()):
            te = ds.index[ds.season_year == yv]
            if pooled:
                t0, t1 = tab.loc[te, 't'].min() - BUF, tab.loc[te, 't'].max() + BUF
                tr = tab.index[(tab.t < t0) | (tab.t > t1)]
                f = feats + ['is_pre', 'is_mon']
            else:
                tr = ds.index[ds.season_year != yv]; f = feats
            m = model_fn(); m.fit(tab.loc[tr, f], tab.loc[tr, 'smdi'])
            pred[te] = m.predict(tab.loc[te, f])
    return pred


def cellwise(model_fn, feats, pooled, n_groups=5, seed=0):
    rng = np.random.default_rng(seed)
    cells = tab.cell_id.unique(); rng.shuffle(cells)
    grp = {c: i % n_groups for i, c in enumerate(cells)}
    g = tab.cell_id.map(grp)
    pred = pd.Series(np.nan, index=tab.index)
    for k in range(n_groups):
        for s in (['all'] if pooled else SEAS):
            sub = tab if pooled else tab[tab.season == s]
            f = feats + (['is_pre', 'is_mon'] if pooled else [])
            tr = sub.index[g[sub.index] != k]; te = sub.index[g[sub.index] == k]
            m = model_fn(); m.fit(tab.loc[tr, f], tab.loc[tr, 'smdi']); pred[te] = m.predict(tab.loc[te, f])
    return pred


runs = {
    'A thesis: seasonal RF, 18 predictors': (rf, F0, False),
    'A0 thesis baseline: seasonal MLR, 18 predictors': (mlr, F0, False),
    'B seasonal RF, 25 predictors (+memory)': (rf, F0 + MEM, False),
    'B0 seasonal MLR, 25 predictors (+memory)': (mlr, F0 + MEM, False),
    'E seasonal RF, 25 predictors, regularized (tested)': (rf_final, F0 + MEM, False),
    'C pooled RF, 18 predictors': (rf, F0, True),
    'D pooled RF, 25 predictors (+memory)': (rf, F0 + MEM, True),
    'D0 pooled MLR, 25 predictors (+memory)': (mlr, F0 + MEM, True),
}
rows = []
for name, (fn, feats, pooled) in runs.items():
    tab['pred'] = loyo(fn, feats, pooled); tab['loyo::' + name[:2].strip()] = tab.pred
    for s in SEAS:
        r = metrics(tab[tab.season == s]); r.update(model=name, cv='LOYO', season=s); rows.append(r)
    if name[0] in 'ABDE' and 'MLR' not in name:
        tab['pred'] = cellwise(fn, feats, pooled)
        for s in SEAS:
            r = metrics(tab[tab.season == s]); r.update(model=name, cv='cell-wise', season=s)
            r['F1_m2'] = f1(tab[tab.season == s].smdi.values, tab[tab.season == s].pred.values, -2.0); rows.append(r)
    print(name, 'done')
# Adopted model (B) with quantile correction learned inside each training fold (out-of-bag predictions of the
# training years -> observed), as applied to the hazard maps: drought-detection skill of the corrected values
q = np.linspace(0, 100, 101)
tab['pred'] = np.nan
for s in SEAS:
    ds = tab[tab.season == s]
    for yv in sorted(ds.season_year.unique()):
        tr, te = ds[ds.season_year != yv], ds.index[ds.season_year == yv]
        imp = SimpleImputer(strategy='median').fit(tr[F0 + MEM])
        m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42, oob_score=True, **RF_INIT)
        m.fit(imp.transform(tr[F0 + MEM]), tr.smdi)
        raw = m.predict(imp.transform(tab.loc[te, F0 + MEM]))
        qe, qo = np.percentile(m.oob_prediction_, q), np.percentile(tr.smdi, q)
        y = np.interp(raw, qe, qo); y = np.where(raw < qe[0], qo[0] + raw - qe[0], y); y = np.where(raw > qe[-1], qo[-1] + raw - qe[-1], y)
        tab.loc[te, 'pred'] = y
for s in SEAS:
    r = metrics(tab[tab.season == s]); r.update(model='B seasonal RF, 25 predictors (+memory)', cv='LOYO + quantile correction', season=s)
    r['F1_m2'] = f1(tab[tab.season == s].smdi.values, tab[tab.season == s].pred.values, -2.0); rows.append(r)
res = pd.DataFrame(rows)[['model', 'cv', 'season', 'R2', 'RMSE', 'MAE', 'R2_season', 'tail_bias', 'F1', 'F1_m2']]
res.to_csv(p('outputs_v3', 'final_model_cv.csv'), index=False)
tab.filter(regex='^(cell_id|year|month|season$|season_year|smdi$|loyo::)').to_csv(p('outputs_v3', 'loyo_predictions_final.csv'), index=False)
print(res.round(3).to_string())
