"""Step 1 - Build the cell-month training table (2001-2015).

Re-creates the predictors of the original training table and adds the new
"soil-moisture memory" predictors. Output: outputs_v3/cell_table.csv

New predictors (motivated by the SMDI recursion SMDI_t = 0.5*SMDI_{t-1} + SD_t/50):
  mem50, mem70, mem85 : SPI-1 passed through a recursive filter F_t = a*F_{t-1} + SPI1_t
                        (a = 0.50, 0.70, 0.85), i.e. exponentially weighted antecedent rainfall
  spi2, spi4          : SPI at 2- and 4-month accumulation
  spi3_l2, spi6_l1    : further lags
"""
import numpy as np, pandas as pd
from common import *

os.makedirs(p('outputs_v3'), exist_ok=True)
years = set(range(2000, END + 1))
P, idx = read_stack('chirps', years)            # (192, 125, 100)
ym = np.array([y * 100 + m for y, m in idx])
months = np.array([m for _, m in idx]); yrs = np.array([y for y, _ in idx])
base = (yrs >= START) & (yrs <= END)

cells, masks = cell_index_masks(P.shape[1:])
statics = {k: read_static(k) for k in ['elev', 'slope', 'sand', 'clay']}

sm = pd.read_csv(p('SMDI_with_cellid.csv'))
sm = sm[(sm.year >= START) & (sm.year <= END)].sort_values(['cell_id', 'year', 'month'])

rows = []
for c in cells.cell_id:
    mk = masks[c]
    pr = np.nanmean(P[:, mk], axis=1)                     # cell-mean precipitation series
    f = {'precip': pr}
    for w in [1, 2, 3, 4, 6, 9, 12]:
        acc = pd.Series(pr).rolling(w, min_periods=w).sum().values
        f[f'spi{w}'] = spi_matrix(acc[:, None], months, base)[:, 0]
    # Precipitation Condition / Anomaly indices (per calendar month, baseline 2001-2015)
    pci = np.full_like(pr, np.nan); pai = np.full_like(pr, np.nan)
    for m in range(1, 13):
        k = months == m; ref = pr[k & base]
        rng = ref.max() - ref.min()
        pci[k] = (pr[k] - ref.min()) / rng * 100 if rng > 0 else 0
        pai[k] = (pr[k] - ref.mean()) / ref.mean() * 100 if ref.mean() >= 1 else np.nan
    f['pci'], f['pai'] = pci, pai
    for a in [0.5, 0.7, 0.85]:
        f[f'mem{int(a*100)}'] = memory_filter(f['spi1'], a)
    df = pd.DataFrame(f); df['year'] = yrs; df['month'] = months
    df['precip_l1'] = df.precip.shift(1)
    df['spi1_l1'] = df.spi1.shift(1); df['spi1_l2'] = df.spi1.shift(2)
    df['spi3_l1'] = df.spi3.shift(1); df['spi3_l2'] = df.spi3.shift(2); df['spi6_l1'] = df.spi6.shift(1)
    for k, v in statics.items():
        df[k] = np.nanmean(v[mk])
    df['cell_id'] = c
    rows.append(df[df.year >= START])
X = pd.concat(rows)

tab = sm.merge(X, on=['cell_id', 'year', 'month'])
tab['month_sin'] = np.sin(2 * np.pi * tab.month / 12); tab['month_cos'] = np.cos(2 * np.pi * tab.month / 12)
tab['season'] = tab.month.map(SEASON_OF_MONTH)
tab['season_year'] = np.where(tab.month <= 2, tab.year - 1, tab.year)
# SMDI with the 2001-2015 baseline (as in the thesis) - recomputed here from GWETROOT
out = []
for c, d in tab.groupby('cell_id'):
    d = d.sort_values(['year', 'month']).copy()
    d['smdi'], d['sd'] = smdi_from_sw(d.gwetroot.values, d.month.values, np.ones(len(d), bool))
    out.append(d)
tab = pd.concat(out).drop(columns=[c for c in ['smdi_old'] if c in tab]).reset_index(drop=True)
tab.to_csv(p('outputs_v3', 'cell_table.csv'), index=False)

# consistency check with the thesis training table
old = pd.read_csv(p('outputs_v2_1', 'training_table.csv')).drop(columns=['smdi_old'])
chk = old.merge(tab, on=['cell_id', 'year', 'month'], suffixes=('_old', ''))
for v in ['smdi', 'precip', 'spi3', 'spi6', 'spi12', 'pci', 'pai', 'elev']:
    print(f'{v:8s} corr with thesis table = {chk[[v + "_old", v]].corr().iloc[0, 1]:.4f}  max|diff| = {np.nanmax(np.abs(chk[v + "_old"] - chk[v])):.4f}')
print(tab.shape, 'rows written to outputs_v3/cell_table.csv')
