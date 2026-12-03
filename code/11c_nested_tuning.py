"""Step 11c - Nested leave-one-year-out tuning of the Random Forest (honest estimate of the tuning gain).

Outer loop: leave one season-year out (as in the thesis). Inner loop: 5-fold cross-validation grouped by
season-year on the remaining years, over a 12-setting grid (min samples per leaf 10/30/50, share of predictors
per split 0.33/0.5, maximum depth 8/12). The best inner setting is refitted on all training years and predicts
the withheld year, so the withheld year is never used to choose the setting.
Writes outputs_v3/nested_tuning.csv (metrics) and outputs_v3/nested_tuning_choices.csv (chosen settings).
"""
import warnings; warnings.filterwarnings('ignore')
import itertools
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from common import *

T = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
B = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1', 'pci', 'pai',
     'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos', 'mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
GRID = [dict(min_samples_leaf=l, max_features=f, max_depth=d) for l, f, d in itertools.product([10, 30, 50], [0.33, 0.5], [8, 12])]
rows, choices = [], []
T['pred'] = np.nan
for s in ['pre', 'mon', 'post']:
    d = T[T.season == s]
    for yv in sorted(d.season_year.unique()):
        tr = d[d.season_year != yv]; te = d.index[d.season_year == yv]
        imp = SimpleImputer(strategy='median').fit(tr[B]); Xtr = imp.transform(tr[B]); ytr = tr.smdi.values
        scores = []
        for g in GRID:
            sse = 0.0
            for a, b in GroupKFold(5).split(Xtr, ytr, tr.season_year):
                m = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **g).fit(Xtr[a], ytr[a])
                sse += np.sum((m.predict(Xtr[b]) - ytr[b]) ** 2)
            scores.append(sse)
        best = GRID[int(np.argmin(scores))]
        m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42, **best).fit(Xtr, ytr)
        T.loc[te, 'pred'] = m.predict(imp.transform(T.loc[te, B]))
        choices.append(dict(season=s, season_year=yv, **best))
    mt = metrics(T[T.season == s]); mt.update(season=s, model='RF, nested-tuned'); rows.append(mt)
    print(s, {k: round(v, 3) for k, v in mt.items() if isinstance(v, float)}, flush=True)
pd.DataFrame(rows).to_csv(p('outputs_v3', 'nested_tuning.csv'), index=False)
ch = pd.DataFrame(choices); ch.to_csv(p('outputs_v3', 'nested_tuning_choices.csv'), index=False)
print(ch.groupby(['min_samples_leaf', 'max_features', 'max_depth']).size().sort_values(ascending=False).head(6))
