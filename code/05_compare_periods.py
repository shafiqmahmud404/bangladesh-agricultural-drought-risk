"""Step 5 - Consistency checks of the hazard maps.

 a) thesis vs improved configuration (2001-2015): class agreement
 b) 2001-2015 vs 2001-2025 record (improved): does the pattern persist with a longer record?
 c) fine-scale hazard aggregated to the 40 cells vs observed cell hazard (Table 11)
 d) split-half test: hazard from 2001-2008 vs 2009-2015 (pattern reproducibility)
Writes outputs_v3/hazard_consistency.csv and outputs_v3/table11_cell_comparison.csv
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import *
from hazard_tools import *

rows = []
def load(cfg, s, per, b):
    ds = gdal.Open(p('outputs_v3', cfg, f'hazard_{s}_{per}.tif'))      # keep a reference while reading
    a = ds.GetRasterBand(b).ReadAsArray().astype(float)
    a[a <= -9999] = np.nan; return a

for s in ['pre', 'mon', 'post']:
    m = np.isfinite(load('improved', s, '2001_2015', 3))
    h_t, h_i, h_25 = [load(c, s, per, 3)[m] for c, per in [('thesis', '2001_2015'), ('improved', '2001_2015'), ('improved', '2001_2025')]]
    c_t, c_i, c_25 = [load(c, s, per, 4)[m] for c, per in [('thesis', '2001_2015'), ('improved', '2001_2015'), ('improved', '2001_2025')]]
    Z = np.load(p('outputs_v3', 'improved', 'seasonal_smdi_corrected.npz'))
    yrs = Z[f'{s}_years']; S = Z[f'{s}_smdi'][:, Z['bd']]
    a = S[(yrs >= 2001) & (yrs <= 2008)]; b = S[(yrs >= 2009) & (yrs <= (2014 if s == 'post' else 2015))]
    ha, hb = hazard_components(a)[2], hazard_components(b)[2]
    rows.append(dict(season=s,
                     thesis_vs_improved_rho=spearmanr(h_t, h_i)[0], thesis_vs_improved_same=np.mean(c_t == c_i),
                     thesis_vs_improved_adj=np.mean(np.abs(c_t - c_i) <= 1),
                     p15_vs_p25_rho=spearmanr(h_i, h_25)[0], p15_vs_p25_same=np.mean(c_i == c_25),
                     p15_vs_p25_VH_retained=np.mean(c_25[c_i == 5] == 5),
                     split_half_rho=spearmanr(ha, hb)[0]))
res = pd.DataFrame(rows).round(3); print(res.to_string()); res.to_csv(p('outputs_v3', 'hazard_consistency.csv'), index=False)

# Table 11 analogue: fine-scale hazard averaged per POWER cell vs observed cell hazard (2001-2015)
tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
cells, cm = cell_index_masks((125, 100))
t11 = []
for s in ['pre', 'mon', 'post']:
    last = 2014 if s == 'post' else 2015
    d = tab[(tab.season == s) & (tab.season_year >= 2001) & (tab.season_year <= last)]
    obs = d.groupby(['season_year', 'cell_id']).smdi.mean().unstack()           # years x cells
    fo, so, _, _ = hazard_components(obs.values)
    fr, sv = load('improved', s, '2001_2015', 1), load('improved', s, '2001_2015', 2)
    ff = np.array([np.nanmean(fr[cm[c]]) for c in obs.columns]); sf = np.array([np.nanmean(sv[cm[c]]) for c in obs.columns])
    ok = np.isfinite(ff)
    pbar = fo.mean(); n = len(obs)
    t11.append(dict(season=s, corr_frequency=np.corrcoef(ff[ok], fo[ok])[0, 1], corr_severity=np.corrcoef(sf[ok], so[ok])[0, 1],
                    sd_obs_frequency=fo.std(), binomial_noise=np.sqrt(pbar * (1 - pbar) / n)))
t11 = pd.DataFrame(t11).round(2); print(t11.to_string()); t11.to_csv(p('outputs_v3', 'table11_cell_comparison.csv'), index=False)
