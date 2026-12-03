"""Step 3 - Fine-scale (0.05 deg) SMDI, quantile correction, drought hazard and its uncertainty.

Usage:  python 03_downscale_and_hazard.py <config>
   config = 'thesis'   : thesis predictor set (18), seasonal RF             (reproduces v2_1)
            'improved' : thesis set + soil-moisture memory predictors (25), seasonal RF  (adopted)
            'pooled'   : as 'improved' but one RF for all seasons with season indicators

Steps
 1. per-pixel predictors for 2001-2025 from CHIRPS (SPI baseline 2001-2015, as for the cells)
 2. final models fitted on all 2001-2015 cell-months; prediction for every pixel-month 2001-2025
 3. seasonal means; season-specific quantile mapping calibrated at the NASA POWER cell scale
    on 2001-2015 (101 quantiles), applied to every pixel and year
 4. hazard (frequency, severity, mean of min-max normalised components, Jenks 5 classes) for
    2001-2015 (main) and 2001-2025 (extension: predictors are unaffected by the POWER shift)
 5. year-bootstrap (200 replicates) of the hazard classes
Outputs in outputs_v3/<config>/
"""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *
from hazard_tools import *

CFG = sys.argv[1] if len(sys.argv) > 1 else 'improved'
F0 = ['precip', 'precip_l1', 'spi1', 'spi3', 'spi6', 'spi9', 'spi12', 'spi1_l1', 'spi1_l2', 'spi3_l1',
      'pci', 'pai', 'elev', 'slope', 'sand', 'clay', 'month_sin', 'month_cos']
MEM = ['mem50', 'mem70', 'mem85', 'spi2', 'spi4', 'spi3_l2', 'spi6_l1']
FEATS = F0 if CFG == 'thesis' else F0 + MEM
OUT = p('outputs_v3', CFG); os.makedirs(OUT, exist_ok=True)
SEAS = {'pre': [3, 4, 5], 'mon': [6, 7, 8, 9], 'post': [10, 11, 12, 1, 2]}
LAST = 2025

# ------------------------------------------------------------------ 1. pixel predictors
P, idx = read_stack('chirps', set(range(2000, LAST + 1)))
T, ny, nx = P.shape
yrs = np.array([a for a, _ in idx]); mon = np.array([b for _, b in idx]); base = (yrs >= START) & (yrs <= END)
valid = np.all(np.isfinite(P), axis=0)                      # land pixels with CHIRPS data
iy, ix = np.where(valid); N = len(iy)
pr = P[:, iy, ix]                                           # (T, N)
feat = {'precip': pr, 'precip_l1': np.vstack([np.full((1, N), np.nan), pr[:-1]])}
for w in [1, 2, 3, 4, 6, 9, 12]:
    acc = pd.DataFrame(pr).rolling(w, min_periods=w).sum().values
    feat[f'spi{w}'] = spi_matrix(acc, mon, base)
pci = np.full_like(pr, np.nan); pai = np.full_like(pr, np.nan)
for m in range(1, 13):
    k = mon == m; ref = pr[k & base]
    lo, hi, mu = ref.min(0), ref.max(0), ref.mean(0)
    pci[k] = np.where(hi > lo, (pr[k] - lo) / np.where(hi > lo, hi - lo, 1) * 100, 0)
    pai[k] = np.where(mu >= 1, (pr[k] - mu) / np.where(mu >= 1, mu, 1) * 100, np.nan)
feat['pci'], feat['pai'] = pci, pai
for a in [0.5, 0.7, 0.85]:
    feat[f'mem{int(a*100)}'] = memory_filter(feat['spi1'], a)
lag = lambda a, L: np.vstack([np.full((L, N), np.nan), a[:-L]])
feat['spi1_l1'], feat['spi1_l2'] = lag(feat['spi1'], 1), lag(feat['spi1'], 2)
feat['spi3_l1'], feat['spi3_l2'], feat['spi6_l1'] = lag(feat['spi3'], 1), lag(feat['spi3'], 2), lag(feat['spi6'], 1)
for s in ['elev', 'slope', 'sand', 'clay']:
    feat[s] = np.broadcast_to(read_static(s)[iy, ix], (T, N))
feat['month_sin'] = np.broadcast_to(np.sin(2 * np.pi * mon / 12)[:, None], (T, N))
feat['month_cos'] = np.broadcast_to(np.cos(2 * np.pi * mon / 12)[:, None], (T, N))
keep_t = yrs >= START                                       # drop the year-2000 spin-up
yrs, mon = yrs[keep_t], mon[keep_t]
feat = {k: v[keep_t].astype('float32') for k, v in feat.items()}
T = len(yrs); sy = np.where(mon <= 2, yrs - 1, yrs)

# ------------------------------------------------------------------ 2. models and prediction
tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
tab['is_pre'] = (tab.season == 'pre').astype(int); tab['is_mon'] = (tab.season == 'mon').astype(int)
POOLED = CFG == 'pooled'
fine = np.full((T, N), np.nan, 'float32')
models = {}
# Random Forest settings (both configs). A more regularized forest (depth 8, leaf 30, 33% predictors) was tested in
# steps 11b/11c/02b: slightly better leave-one-year-out R2 but clearly lower cell-wise R2, so it was not adopted.
RF_SET = dict(max_depth=12, min_samples_leaf=10, max_features=0.5)
new_rf = lambda: make_pipeline(SimpleImputer(strategy='median'),
                               RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42, **RF_SET))
if POOLED:                               # one model for all seasons, with season indicators
    FX = FEATS + ['is_pre', 'is_mon']
    mdl = new_rf(); mdl.fit(tab[FX], tab.smdi); models['all'] = mdl
for s, ms in SEAS.items():
    if not POOLED:
        d = tab[tab.season == s]; FX = FEATS
        mdl = new_rf(); mdl.fit(d[FX], d.smdi); models[s] = mdl
    for t in np.where(np.isin(mon, ms))[0]:
        cols = [feat[f][t] for f in FEATS]
        if POOLED:
            cols += [np.full(N, float(s == 'pre'), 'float32'), np.full(N, float(s == 'mon'), 'float32')]
        fine[t] = mdl.predict(np.column_stack(cols))
    print('predicted', s)
FEATS_SAVED = FX

# ------------------------------------------------------------------ 3. seasonal means + QM
cells, cmask = cell_index_masks((ny, nx))
cell_of_pix = {c: np.where(cmask[c][iy, ix])[0] for c in cells.cell_id}
obs = tab.groupby(['season', 'cell_id', 'season_year']).smdi.mean()
season_years = {'pre': range(2001, LAST + 1), 'mon': range(2001, LAST + 1), 'post': range(2001, LAST)}  # complete seasons only
S_corr, qm_info = {}, {}
for s, ms in SEAS.items():
    yl = list(season_years[s])
    S = np.array([np.nanmean(fine[np.isin(mon, ms) & (sy == y)], 0) for y in yl])   # (n_years, N)
    # calibration sample: cell footprint means, 2001-2015 complete seasons
    yc = [y for y in yl if y <= (END - 1 if s == 'post' else END)]
    est, ob = [], []
    for c, pix in cell_of_pix.items():
        for y in yc:
            est.append(np.nanmean(S[yl.index(y), pix])); ob.append(obs.loc[(s, c, y)])
    est, ob = np.array(est), np.array(ob)
    qs = np.linspace(0, 100, 101)
    qe, qo = np.percentile(est, qs), np.percentile(ob, qs)
    def qmap(x, qe=qe, qo=qo):
        # linear interpolation inside the calibration range, constant shift beyond it
        y = np.interp(x, qe, qo)
        y = np.where(x < qe[0], qo[0] + (x - qe[0]), y)
        return np.where(x > qe[-1], qo[-1] + (x - qe[-1]), y)
    Sc = qmap(S)
    S_corr[s] = (yl, Sc)
    est_c = qmap(est)
    pd.DataFrame(dict(observed=ob, uncorrected=est, corrected=est_c)).to_csv(os.path.join(OUT, f'qm_cells_{s}.csv'), index=False)
    sev = lambda a: np.mean(-a[a <= -1]) if np.any(a <= -1) else np.nan
    bdp = bd_mask()[iy, ix]
    qm_info[s] = dict(obs_mean=ob.mean(), unc_mean=est.mean(), cor_mean=est_c.mean(),
                      obs_sev=sev(ob), unc_sev=sev(est), cor_sev=sev(est_c),
                      pixel_sd_corrected=np.nanstd(Sc[[i for i, y in enumerate(yl) if y in yc]][:, bdp]),
                      obs_sd=ob.std(), unc_sd=est.std(), cor_sd=est_c.std(),
                      obs_freq=np.mean(ob <= -1), unc_freq=np.mean(est <= -1), cor_freq=np.mean(est_c <= -1),
                      r_cell_obs_vs_fine=np.corrcoef(est, ob)[0, 1],
                      iqr_stretch=(qo[75] - qo[25]) / (qe[75] - qe[25]))
pd.DataFrame(qm_info).T.round(3).to_csv(os.path.join(OUT, 'quantile_mapping_check.csv'))
print(pd.DataFrame(qm_info).T.round(3))

# ------------------------------------------------------------------ 4./5. hazard, bootstrap
bd = bd_mask()[iy, ix]                                    # Bangladesh pixels among valid ones
gt, prj = geotransform()
summary, stab_rows = [], []
for period, last in [('2001_2015', END), ('2001_2025', LAST)]:
    for s in SEAS:
        yl, Sc = S_corr[s]
        sel = [i for i, y in enumerate(yl) if y <= (last - 1 if s == 'post' else last)]
        Sp = Sc[sel][:, bd]
        freq, sev, H, mag = hazard_components(Sp)
        br = jenks_breaks(H); cl = classify(H, br)
        # rasters
        out = np.full((5, ny, nx), -9999, 'float32')
        pix = (iy[bd], ix[bd])
        for b, a in enumerate([freq, sev, H, cl, mag]):
            out[b][pix] = a
        drv = gdal.GetDriverByName('GTiff')
        ds = drv.Create(os.path.join(OUT, f'hazard_{s}_{period}.tif'), nx, ny, 5, gdal.GDT_Float32, ['COMPRESS=DEFLATE'])
        ds.SetGeoTransform(gt); ds.SetProjection(prj)
        for b, name in enumerate(['frequency', 'severity', 'hazard_index', 'hazard_class', 'freq_x_severity']):
            band = ds.GetRasterBand(b + 1); band.WriteArray(out[b]); band.SetNoDataValue(-9999); band.SetDescription(name)
        ds = None
        for c in range(1, 6):
            summary.append(dict(period=period, season=s, cls=c, pixels=int(np.sum(cl == c)), share=np.mean(cl == c) * 100))
        st = bootstrap_stability(Sp, lambda X: hazard_components(X)[2], B=200)
        st_m = bootstrap_stability(Sp, lambda X: minmax(hazard_components(X)[3]), B=200)
        n_ev = np.round(freq * len(sel)).astype(int)
        vh = cl == 5
        stab_rows.append(dict(period=period, season=s, n_seasons=len(sel),
                              spearman_freq_sev=pd.Series(freq).corr(pd.Series(sev), method='spearman'),
                              mean_events_in_VeryHigh=n_ev[vh].mean(), share_px_le2_events=np.mean(n_ev <= 2),
                              boot_same_class=st['share_same'], boot_same_or_adj=st['share_adjacent'],
                              boot_rho_median=st['rho_median'], boot_rho_p05=st['rho_p05'],
                              VH_robust_share=np.mean(st['p_veryhigh'][vh] >= 0.5),
                              prod_boot_same_class=st_m['share_same'], prod_boot_rho_median=st_m['rho_median']))
        np.save(os.path.join(OUT, f'p_veryhigh_{s}_{period}.npy'), st['p_veryhigh'])
        print(period, s, {k: round(v, 3) if isinstance(v, float) else v for k, v in stab_rows[-1].items()})
pd.DataFrame(summary).to_csv(os.path.join(OUT, 'hazard_class_summary.csv'), index=False)
pd.DataFrame(stab_rows).round(3).to_csv(os.path.join(OUT, 'hazard_stability.csv'), index=False)
np.savez_compressed(os.path.join(OUT, 'seasonal_smdi_corrected.npz'), iy=iy, ix=ix, bd=bd,
                    **{f'{s}_years': np.array(S_corr[s][0]) for s in SEAS}, **{f'{s}_smdi': S_corr[s][1].astype('float32') for s in SEAS})
import joblib; joblib.dump(dict(models=models, features=FEATS_SAVED, pooled=POOLED), os.path.join(OUT, 'rf_models.joblib'), compress=3)
print('done ->', OUT)
