"""Step 2 - Leave-one-year-out (LOYO) experiments: reproduce the thesis model and test improvements.

Writes outputs_v3/experiments_loyo.csv and outputs_v3/noise_ceiling.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *

tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
F0 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
      'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
MEM = ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
F1 = F0 + MEM
SEAS = ['pre', 'mon', 'post']


def rf():
    return make_pipeline(SimpleImputer(strategy='median'),
                         RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=10,
                                               max_features=0.5, n_jobs=-1, random_state=42))


def hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_depth=4, min_samples_leaf=30,
                                         l2_regularization=1.0, random_state=42)


def mlr():
    return make_pipeline(SimpleImputer(strategy='median'), LinearRegression())


def loyo(model_fn, feats, pooled=False, target='smdi', data=None):
    """Returns out-of-fold predictions for all rows. Folds = season-years (per season)."""
    d = tab if data is None else data
    pred = pd.Series(np.nan, index=d.index)
    for s in SEAS:
        ds = d[d.season == s]
        for yv in sorted(ds.season_year.unique()):
            te = ds.index[ds.season_year == yv]
            if pooled:   # train on all seasons, withholding the same season-year of every season
                tr = d.index[(d.season_year != yv)]
                f = feats + ['is_pre', 'is_mon']
            else:
                tr = ds.index[ds.season_year != yv]; f = feats
            m = model_fn(); m.fit(d.loc[tr, f], d.loc[tr, target])
            pred[te] = m.predict(d.loc[te, f])
    return pred


tab['is_pre'] = (tab.season == 'pre').astype(int); tab['is_mon'] = (tab.season == 'mon').astype(int)

runs = {
    'RF, thesis predictors (18)': (rf, F0, False),
    'MLR, thesis predictors (18)': (mlr, F0, False),
    'RF, + memory predictors (25)': (rf, F1, False),
    'MLR, + memory predictors (25)': (mlr, F1, False),
    'GBM, + memory predictors (25)': (hgb, F1, False),
    'RF pooled seasons, + memory (25)': (rf, F1, True),
    'GBM pooled seasons, + memory (25)': (hgb, F1, True),
}
res = []
for name, (fn, feats, pooled) in runs.items():
    tab['pred'] = loyo(fn, feats, pooled)
    for s in SEAS:
        mt = metrics(tab[tab.season == s]); mt.update(model=name, season=s); res.append(mt)
    tab[f'pred::{name}'] = tab['pred']
    print(name, ' '.join(f"{s}:{r['R2']:.3f}/{r['R2_season']:.3f}" for s in SEAS for r in res[-3:] if r['season'] == s))
res = pd.DataFrame(res)[['model', 'season', 'R2', 'RMSE', 'MAE', 'R2_season', 'tail_bias', 'F1']]
res.to_csv(p('outputs_v3', 'experiments_loyo.csv'), index=False)
tab.filter(regex='^(cell_id|year|month|season|season_year|smdi|pred::)').to_csv(p('outputs_v3', 'experiments_loyo_predictions.csv'), index=False)

# ------------------------------------------------------------ noise ceiling from GWETROOT rounding
# GWETROOT is published with 2 decimals. Two independent sub-rounding perturbations (U(-0.005,0.005))
# give two equally plausible SMDI series; their correlation measures the reliability of SMDI.
rng = np.random.default_rng(0)
rel = []
for s in SEAS:
    rs = []
    for rep in range(20):
        sims = []
        for _ in range(2):
            out = []
            for c, d in tab.groupby('cell_id'):
                sw = d.gwetroot.values + rng.uniform(-0.005, 0.005, len(d))
                out.append(pd.Series(smdi_from_sw(sw, d.month.values, np.ones(len(d), bool))[0], index=d.index))
            sims.append(pd.concat(out))
        k = tab.season == s
        rs.append(np.corrcoef(sims[0][k], sims[1][k])[0, 1])
        # correlation of the published-value SMDI with a perturbed version
    rel.append(dict(season=s, reliability_r=np.mean(rs), max_explainable_R2=np.mean(rs)))
rel = pd.DataFrame(rel); print(rel.round(3)); rel.to_csv(p('outputs_v3', 'noise_ceiling.csv'), index=False)
print(res.round(3).to_string())
