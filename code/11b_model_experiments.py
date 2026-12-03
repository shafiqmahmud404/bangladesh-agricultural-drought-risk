"""Step 11b - Model-structure experiments (leave-one-year-out), same 25 predictors as the adopted model.

  RF (adopted)         300 trees, depth 12, leaf 10, 50% features
  RF regularized       depth 8, leaf 30, 33% features
  RF strongly reg.     leaf 50, 33% features
  RF rainfall-only     SPI / lag / memory predictors only (no precip, PCI, PAI, static, month)
  Ridge                standardized predictors, alpha chosen by inner CV
  RF + Ridge average
  GBM monotonic        gradient boosting constrained to increase with every SPI / memory predictor
  Seasonal-mean RF     target = seasonal-mean SMDI, predictors averaged over the season (what the hazard uses)
Writes outputs_v3/model_experiments.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *

T = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
F0 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
      'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
B = F0 + ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
RAIN = [f for f in B if f.startswith(('spi', 'mem'))]
SEAS = ['pre', 'mon', 'post']

RF = lambda **k: make_pipeline(SimpleImputer(strategy='median'), RandomForestRegressor(
    n_estimators=300, n_jobs=-1, random_state=42, **{**dict(max_depth=12, min_samples_leaf=10, max_features=0.5), **k}))
RIDGE = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
mono = [1 if f.startswith(('spi', 'mem')) else 0 for f in B]
GBM = lambda: make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.03, max_depth=3, min_samples_leaf=40, l2_regularization=1.0, monotonic_cst=mono, random_state=42))

models = {'RF (adopted)': (RF, B), 'RF regularized': (lambda: RF(max_depth=8, min_samples_leaf=30, max_features=0.33), B),
          'RF strongly regularized': (lambda: RF(max_depth=None, min_samples_leaf=50, max_features=0.33), B),
          'RF rainfall-only': (RF, RAIN), 'Ridge': (RIDGE, B), 'GBM monotonic': (GBM, B)}
res = []; preds = {}
for name, (mk, feats) in models.items():
    pr = pd.Series(np.nan, index=T.index)
    for s in SEAS:
        d = T[T.season == s]
        for yv in sorted(d.season_year.unique()):
            te = d.index[d.season_year == yv]; tr = d.index[d.season_year != yv]
            pr[te] = mk().fit(T.loc[tr, feats], T.loc[tr, 'smdi']).predict(T.loc[te, feats])
    preds[name] = pr
for name in list(preds) + ['RF + Ridge average', 'RF regularized + Ridge average']:
    if name == 'RF + Ridge average':
        preds[name] = 0.5 * (preds['RF (adopted)'] + preds['Ridge'])
    if name == 'RF regularized + Ridge average':
        preds[name] = 0.5 * (preds['RF regularized'] + preds['Ridge'])
    T['pred'] = preds[name]
    for s in SEAS:
        mt = metrics(T[T.season == s]); mt.update(model=name, season=s); res.append(mt)
    r = pd.DataFrame(res); r = r[r.model == name]
    print(f'{name:32s} R2 ' + '/'.join(f'{v:.3f}' for v in r.R2) + '  R2_season ' + '/'.join(f'{v:.3f}' for v in r.R2_season)
          + '  F1 ' + '/'.join(f'{v:.2f}' for v in r.F1), flush=True)

# ---- seasonal-mean model: one row per cell and season-year
agg = T.groupby(['season', 'cell_id', 'season_year'])[B + ['smdi']].mean().reset_index()
pr = pd.Series(np.nan, index=agg.index)
for s in SEAS:
    d = agg[agg.season == s]
    for yv in sorted(d.season_year.unique()):
        te = d.index[d.season_year == yv]; tr = d.index[d.season_year != yv]
        pr[te] = RF(min_samples_leaf=5).fit(agg.loc[tr, B], agg.loc[tr, 'smdi']).predict(agg.loc[te, B])
for s in SEAS:
    k = agg.season == s
    res.append(dict(model='Seasonal-mean RF', season=s, R2=np.nan, R2_season=r2(agg.smdi[k], pr[k]),
                    F1=f1(agg.smdi[k].values, pr[k].values), RMSE=np.nan, MAE=np.nan, tail_bias=np.nan))
print('Seasonal-mean RF                 R2_season ' + '/'.join(f"{r2(agg.smdi[agg.season == s], pr[agg.season == s]):.3f}" for s in SEAS))
pd.DataFrame(res)[['model', 'season', 'R2', 'R2_season', 'RMSE', 'MAE', 'tail_bias', 'F1']].to_csv(p('outputs_v3', 'model_experiments.csv'), index=False)
