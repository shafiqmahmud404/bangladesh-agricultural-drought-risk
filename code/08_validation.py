"""Step 8 - Independent validation of the drought hazard maps (2001-2015).

Independent references (none of them is used to build the hazard):
 A. CDMP II (2013) drought-vulnerable upazilas, ranked by severity for Rabi, Kharif-I and Kharif-II,
    identified from BARC drought maps (Ministry of Disaster Management and Relief)  -> spatial, by season
 B. FAO ASIS Historic Agricultural Drought Frequency 1984-2025 (VHI-based, cropland)  -> spatial
 C. FAO ASIS weighted-mean VHI of each growing season, 2001-2015                      -> year-by-year
 D. BBS national Aus, Aman and Boro rice yields 2000-01 to 2014-15                    -> year-by-year impacts
 E. Drought years documented in the CDMP II report (MODIS NDVI, 2001 and 2009)        -> events
Season matching: pre-monsoon <-> Kharif-I and ASIS GS1 (Boro, ~Feb-May); monsoon <-> Kharif-II and ASIS GS2
(Aman, ~Aug-Nov); post-monsoon <-> Rabi.
Writes outputs_v3/validation/*.csv and outputs_v3/figures/fig14_validation*.png
"""
import re, difflib, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from osgeo import ogr
from scipy.stats import spearmanr, pearsonr, mannwhitneyu
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *

V = p('outputs_v3', 'validation'); FIG = p('outputs_v3', 'figures')
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
CDMP_COL = {'pre': 'k1', 'mon': 'k2', 'post': 'rabi'}
CDMP_NAME = {'pre': 'Kharif-I', 'mon': 'Kharif-II', 'post': 'Rabi'}
gt, prj = geotransform(); mask = bd_mask(); NY, NX = mask.shape


def hz(cfg, s, b, per='2001_2015'):
    ds = gdal.Open(p('outputs_v3', cfg, f'hazard_{s}_{per}.tif')); a = ds.GetRasterBand(b).ReadAsArray().astype(float)
    a[a <= -9999] = np.nan; return a


# ------------------------------------------------------------------ upazila zones on the 0.05 deg grid
def rasterize(path, field):
    src = ogr.Open(path); lyr = src.GetLayer()
    names = {}
    mem = gdal.GetDriverByName('MEM').Create('', NX, NY, 1, gdal.GDT_Int32); mem.SetGeoTransform(gt); mem.SetProjection(prj)
    mem.GetRasterBand(1).Fill(0)
    for k, f in enumerate(lyr, start=1):
        names[k] = f.GetField(field)
    # burn feature index (FID+1) - use a temporary attribute-free approach: one feature at a time
    lyr.ResetReading()
    for k, f in enumerate(lyr, start=1):
        tmp = ogr.GetDriverByName('Memory').CreateDataSource(''); tl = tmp.CreateLayer('t', lyr.GetSpatialRef())
        tf = ogr.Feature(tl.GetLayerDefn()); tf.SetGeometry(f.GetGeometryRef().Clone()); tl.CreateFeature(tf)
        gdal.RasterizeLayer(mem, [1], tl, burn_values=[k], options=['ALL_TOUCHED=FALSE'])
    return mem.ReadAsArray(), names


up_id, up_names = rasterize(os.path.join(V, 'boundaries', 'geoBoundaries-BGD-ADM3_simplified.geojson'), 'shapeName')
di_id, di_names = rasterize(os.path.join(V, 'boundaries', 'geoBoundaries-BGD-ADM2_simplified.geojson'), 'shapeName')
rows = []
for k, nm in up_names.items():
    pix = up_id == k
    if pix.sum() == 0:
        continue
    d = np.bincount(di_id[pix]).argmax()
    rows.append(dict(uid=k, upazila=nm, district=di_names.get(d, ''), npix=int(pix.sum())))
U = pd.DataFrame(rows)
for s in SEAS:
    for cfg, tag in [('improved', ''), ('thesis', '_thesis')]:
        H, C = hz(cfg, s, 3), hz(cfg, s, 4)
        F = hz(cfg, s, 1)
        U[f'H_{s}{tag}'] = [np.nanmean(H[up_id == k]) for k in U.uid]
        U[f'F_{s}{tag}'] = [np.nanmean(F[up_id == k]) for k in U.uid]
        U[f'VH_{s}{tag}'] = [np.nanmean(C[up_id == k] == 5) for k in U.uid]   # share of Very High pixels
    pv = np.full(mask.shape, np.nan)
    Z = np.load(p('outputs_v3', 'improved', 'seasonal_smdi_corrected.npz')); iy, ix, bd = Z['iy'], Z['ix'], Z['bd']
    pv[iy[bd], ix[bd]] = np.load(p('outputs_v3', 'improved', f'p_veryhigh_{s}_2001_2015.npy'))
    U[f'PVH_{s}'] = [np.nanmean(pv[up_id == k]) for k in U.uid]


# ------------------------------------------------------------------ A. CDMP II hotspot upazilas
def norm(x):
    x = str(x).lower().replace('sadar', '').replace('upazila', '')
    x = re.sub(r'[^a-z]', '', x)
    return x


ALIAS = {'chittagong': 'chattogram', 'bogra': 'bogura', 'jessore': 'jashore', 'barisal': 'barishal',
         'comilla': 'cumilla', 'nawabganj': 'chapainawabganj', 'chapainababganj': 'chapainawabganj'}
cd = pd.read_csv(os.path.join(V, 'cdmp_drought_hotspots.csv'))
dist_list = U.district.unique()
dn = {norm(d): d for d in dist_list}


def match_district(d):
    k = norm(d); k = ALIAS.get(k, k)
    for cand in [k, k.replace('m', 'd', 1) if k.startswith('m') else k]:
        hit = difflib.get_close_matches(cand, list(dn) + [ALIAS.get(x, x) for x in dn], n=1, cutoff=0.6)
        if hit:
            h = hit[0]
            inv = {ALIAS.get(x, x): x for x in dn}
            return dn.get(h) or dn.get(inv.get(h, h))
    return None


def match_upazila(row):
    d = match_district(row.district)
    cand = U[U.district == d] if d else U
    names = {norm(n): uid for n, uid in zip(cand.upazila, cand.uid)}
    if not names:
        return None, d
    k = norm(row.upazila)
    if k == '' and 'sadar' in str(row.upazila).lower():
        k = norm(d)                                   # "<District> Sadar"
    opts = [k] + ([('d' + k[1:])] if k.startswith('m') else [])
    for o in opts:
        hit = difflib.get_close_matches(o, list(names), n=1, cutoff=0.7)
        if hit:
            return names[hit[0]], d
    return None, d


m = [match_upazila(r) for r in cd.itertuples()]
cd['uid'] = [a for a, _ in m]; cd['district_matched'] = [b for _, b in m]
cd.to_csv(os.path.join(V, 'cdmp_hotspots_matched.csv'), index=False)
print(f'CDMP upazilas matched: {cd.uid.notna().sum()} of {len(cd)}')
cdm = cd.dropna(subset=['uid']).drop_duplicates('uid')


def auc(pos, neg):
    u = mannwhitneyu(pos, neg, alternative='greater')
    return u.statistic / (len(pos) * len(neg)), u.pvalue


resA = []
for s in SEAS:
    col = CDMP_COL[s]
    listed = cdm[cdm[col].notna()]
    inlist = U.uid.isin(listed.uid)
    for tag, lab in [('', 'adopted model (25 predictors)'), ('_thesis', 'initial model (18 predictors)')]:
        h = U[f'H_{s}{tag}']
        a, pval = auc(h[inlist].dropna(), h[~inlist].dropna())
        lst = listed.merge(U[['uid', f'H_{s}{tag}']], on='uid')
        rho, prho = spearmanr(-lst[col], lst[f'H_{s}{tag}'])            # more severe (lower rank) <-> higher hazard?
        vh = U[f'VH_{s}{tag}'] >= 0.5
        resA.append(dict(season=s, cdmp_season=CDMP_NAME[s], model=lab, n_listed=int(inlist.sum()), n_other=int((~inlist).sum()),
                         mean_H_listed=h[inlist].mean(), mean_H_other=h[~inlist].mean(), AUC=a, p_value=pval,
                         spearman_severity=rho, p_spearman=prho,
                         share_VH_upazilas_listed=np.mean(inlist[vh]) if vh.any() else np.nan, base_rate=np.mean(inlist)))
resA = pd.DataFrame(resA); resA.round(3).to_csv(os.path.join(V, 'validation_cdmp.csv'), index=False); print(resA.round(3).to_string())

# Why? Compare with *absolute* (non-standardized) dryness: mean seasonal CHIRPS rainfall and mean GWETROOT,
# 2001-2015. If these separate the listed upazilas, the official list reflects chronic dryness, which a
# standardized index (SMDI) cannot show by construction.
Pm, idxP = read_stack('chirps', set(range(2001, 2016)))
monP = np.array([b for _, b in idxP])
cells, cmask = cell_index_masks(mask.shape)
gw = tab.groupby(['season', 'cell_id']).gwetroot.mean() if 'tab' in dir() else None
tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
gw = tab.groupby(['season', 'cell_id']).gwetroot.mean()
SM = {'pre': [3, 4, 5], 'mon': [6, 7, 8, 9], 'post': [10, 11, 12, 1, 2]}
resA2 = []
for s in SEAS:
    rain = np.nanmean(Pm[np.isin(monP, SM[s])], 0) * len(SM[s])           # mean seasonal total (mm)
    gwr = np.full(mask.shape, np.nan)
    for c, mk in cmask.items():
        gwr[mk] = gw.loc[(s, c)]
    U[f'rain_{s}'] = [np.nanmean(rain[up_id == k]) for k in U.uid]
    U[f'gw_{s}'] = [np.nanmean(gwr[up_id == k]) for k in U.uid]
    inlist = U.uid.isin(cdm[cdm[CDMP_COL[s]].notna()].uid)
    for v, lab in [(f'rain_{s}', 'low seasonal rainfall (CHIRPS)'), (f'gw_{s}', 'low mean soil wetness (NASA POWER)')]:
        x = -U[v]
        a, pv_ = auc(x[inlist].dropna(), x[~inlist].dropna())
        resA2.append(dict(season=s, indicator=lab, AUC=a, p_value=pv_, mean_listed=U[v][inlist].mean(), mean_other=U[v][~inlist].mean()))
resA2 = pd.DataFrame(resA2); resA2.round(3).to_csv(os.path.join(V, 'validation_cdmp_dryness.csv'), index=False); print(resA2.round(3).to_string())

# robust Very High (P >= 0.5) upazilas vs list
rob = []
for s in SEAS:
    inlist = U.uid.isin(cdm[cdm[CDMP_COL[s]].notna()].uid)
    r = U[f'PVH_{s}'] >= 0.5
    rob.append(dict(season=s, n_robust=int(r.sum()), share_listed_robust=np.mean(inlist[r]) if r.any() else np.nan, base_rate=np.mean(inlist)))
pd.DataFrame(rob).round(3).to_csv(os.path.join(V, 'validation_cdmp_robust.csv'), index=False); print(pd.DataFrame(rob).round(3))

# ------------------------------------------------------------------ B. FAO ASIS historic drought frequency
hdf = pd.read_csv(os.path.join(V, 'asis_hdf.csv'))
for c in [c for c in hdf if c.startswith('hdf_')]:
    hdf.loc[hdf[c] > 100, c] = np.nan
resB = []
MATCH = {'pre': 'GS1', 'mon': 'GS2', 'post': 'GS2'}
for s in SEAS:
    H = hz('improved', s, 3); F = hz('improved', s, 1)
    Hk = np.array([np.nanmean(H[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]) for r, c in zip(hdf.row, hdf.col)])   # 0.15 deg window
    Fk = np.array([np.nanmean(F[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]) for r, c in zip(hdf.row, hdf.col)])
    for al in ['AL30', 'AL50']:
        v = hdf[f'hdf_{MATCH[s]}_{al}'].values; ok = np.isfinite(v) & np.isfinite(Hk)
        resB.append(dict(season=s, asis=f'{MATCH[s]} {al}', n=int(ok.sum()), spearman_H=spearmanr(Hk[ok], v[ok])[0],
                         spearman_F=spearmanr(Fk[ok], v[ok])[0], asis_mean=np.mean(v[ok])))
# upazila-level: CDMP list vs ASIS (do the two references agree with each other?)
hdf['uid'] = [up_id[r, c] for r, c in zip(hdf.row, hdf.col)]
for s in SEAS:
    g = hdf.groupby('uid')[f'hdf_{MATCH[s]}_AL30'].mean()
    inl = g.index.isin(cdm[cdm[CDMP_COL[s]].notna()].uid)
    a, pv_ = auc(g[inl].dropna(), g[~inl].dropna())
    resB.append(dict(season=s, asis=f'{MATCH[s]} AL30 vs CDMP {CDMP_NAME[s]} (AUC)', n=int(len(g)), spearman_H=np.nan, spearman_F=np.nan, asis_mean=a))
resB = pd.DataFrame(resB); resB.round(3).to_csv(os.path.join(V, 'validation_asis_hdf.csv'), index=False); print(resB.round(3).to_string())

# ------------------------------------------------------------------ C. FAO ASIS seasonal VHI, year by year
mv = pd.read_csv(os.path.join(V, 'asis_mvhi.csv'))
vcols = [c for c in mv if c.startswith('vhi_')]
for c in vcols:
    mv.loc[(mv[c] > 1.0) | (mv[c] < 0), c] = np.nan
Z = np.load(p('outputs_v3', 'improved', 'seasonal_smdi_corrected.npz')); iy, ix = Z['iy'], Z['ix']
pix_index = {(r, c): k for k, (r, c) in enumerate(zip(iy, ix))}
tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
resC, yearly = [], []
for s, gs in [('pre', 'GS1'), ('mon', 'GS2'), ('post', 'GS2')]:
    yrs = Z[f'{s}_years']; S = Z[f'{s}_smdi']
    sel = [i for i, y in enumerate(yrs) if 2001 <= y <= 2015]
    vhi_y = np.array([mv[f'vhi_{gs}_{y if s != "post" else y}'].values for y in yrs[sel]])     # years x points
    k = [pix_index.get((r, c)) for r, c in zip(mv.row, mv.col)]
    ok = np.array([kk is not None for kk in k])
    smdi_pts = np.array([S[i][[kk for kk in k if kk is not None]] for i in sel])                  # years x points
    vhi_pts = vhi_y[:, ok]
    nat_vhi = np.nanmean(vhi_pts, 1); nat_smdi = np.nanmean(smdi_pts, 1)
    obs = tab[tab.season == s].groupby('season_year').smdi.mean().reindex(yrs[sel]).values
    rr = [spearmanr(smdi_pts[:, j], vhi_pts[:, j])[0] for j in range(vhi_pts.shape[1]) if np.isfinite(vhi_pts[:, j]).sum() >= 10]
    # spatial: frequency of VHI < 0.35 (FAO drought threshold) vs model frequency at the same points
    f_vhi = np.nanmean(vhi_pts < 0.35, 0); f_mod = np.nanmean(smdi_pts <= -1, 0)
    good = np.isfinite(vhi_pts).sum(0) >= 10
    r_nat, p_nat = pearsonr(nat_smdi, nat_vhi); r_obs, p_obs = pearsonr(obs, nat_vhi)
    resC.append(dict(season=s, asis_season=gs, n_points=int(vhi_pts.shape[1]), r_national_model=r_nat, p_model=p_nat,
                     r_national_observed_SMDI=r_obs, p_observed=p_obs, median_pointwise_rho=np.nanmedian(rr),
                     spearman_freq=spearmanr(f_mod[good], f_vhi[good])[0]))
    for y, a, b, o in zip(yrs[sel], nat_smdi, nat_vhi, obs):
        yearly.append(dict(season=s, year=int(y), model_smdi=a, observed_smdi=o, asis_vhi=b))
resC = pd.DataFrame(resC); resC.round(3).to_csv(os.path.join(V, 'validation_asis_vhi.csv'), index=False); print(resC.round(3).to_string())
yearly = pd.DataFrame(yearly); yearly.to_csv(os.path.join(V, 'validation_yearly_series.csv'), index=False)

# ------------------------------------------------------------------ D. BBS national rice yields
y = pd.read_csv(os.path.join(V, 'bbs_rice_national.csv'))
y['y0'] = y.fy.str[:4].astype(int)
y = y[(y.y0 >= 2000) & (y.y0 <= 2014)].copy()
for c in ['aus_yield', 'aman_yield', 'boro_yield']:
    b = np.polyfit(y.y0, y[c], 1); y[c + '_anom'] = (y[c] - np.polyval(b, y.y0)) / np.polyval(b, y.y0) * 100     # % from linear trend
resD = []
links = [('aus_yield_anom', 'pre', 0, 'Aus (sown Mar-Apr) vs pre-monsoon SMDI of the same year'),
         ('aman_yield_anom', 'mon', 0, 'Aman vs monsoon SMDI of the same year'),
         ('aman_yield_anom', 'post', 0, 'Aman vs post-monsoon SMDI (Oct-Feb) of the same year'),
         ('boro_yield_anom', 'pre', 1, 'Boro (harvest Apr-May) vs pre-monsoon SMDI of the harvest year')]
for col, s, lag, lab in links:
    ys = yearly[yearly.season == s].set_index('year')
    d = pd.DataFrame(dict(yld=y.set_index('y0')[col]))
    d.index = d.index + lag
    d = d.join(ys, how='inner').dropna()
    rm, pm = pearsonr(d.model_smdi, d.yld); ro, po = pearsonr(d.observed_smdi, d.yld)
    resD.append(dict(link=lab, n=len(d), r_model=rm, p_model=pm, r_observed=ro, p_observed=po))
resD = pd.DataFrame(resD); resD.round(3).to_csv(os.path.join(V, 'validation_yields.csv'), index=False); print(resD.round(3).to_string())

# ------------------------------------------------------------------ E. documented events (CDMP II, 2013)
ev = []
for s, yrs_ in [('pre', [2001, 2009])]:
    ys = yearly[yearly.season == s].set_index('year')
    for yy in yrs_:
        ev.append(dict(event=f'{yy} dry season (Jan-May), MODIS NDVI', season=s, model_smdi=ys.loc[yy, 'model_smdi'],
                       observed_smdi=ys.loc[yy, 'observed_smdi'], asis_vhi=ys.loc[yy, 'asis_vhi'],
                       model_rank_driest=int(ys.model_smdi.rank().loc[yy]), observed_rank_driest=int(ys.observed_smdi.rank().loc[yy])))
ev = pd.DataFrame(ev); ev.round(3).to_csv(os.path.join(V, 'validation_events.csv'), index=False); print(ev.round(3).to_string())
U.to_csv(os.path.join(V, 'upazila_hazard.csv'), index=False)

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
cmapH = plt.get_cmap('YlOrRd')
src = ogr.Open(os.path.join(V, 'boundaries', 'geoBoundaries-BGD-ADM3_simplified.geojson')); lyr = src.GetLayer()
geoms = []
for k, f in enumerate(lyr, start=1):
    g = f.GetGeometryRef(); polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == 'MULTIPOLYGON' else [g]
    geoms.append((k, [np.array(pg.GetGeometryRef(0).GetPoints())[:, :2] for pg in polys]))
for j, s in enumerate(SEAS):
    ax = axs[j]; Hs = U.set_index('uid')[f'H_{s}']; lo, hi = Hs.quantile(0.02), Hs.quantile(0.98)
    listed = set(cdm[cdm[CDMP_COL[s]].notna()].uid)
    for k, rings in geoms:
        v = Hs.get(k, np.nan)
        for xy in rings:
            ax.fill(xy[:, 0], xy[:, 1], color=cmapH((v - lo) / (hi - lo)) if np.isfinite(v) else '0.9', lw=0)
            if k in listed:
                ax.plot(xy[:, 0], xy[:, 1], color='#08306b', lw=1.0)
    ax.set_aspect('equal'); ax.set_xlim(88, 92.7); ax.set_ylim(20.6, 26.7)
    r = resA[(resA.season == s) & resA.model.str.startswith('adopted')].iloc[0]
    ax.set_title(f'{NAMES[s]} hazard\nvs CDMP {CDMP_NAME[s]} list: AUC = {r.AUC:.2f}', fontsize=11)
    if j == 0:
        ax.plot([], [], color='#08306b', lw=1.2, label='CDMP drought-prone upazila'); ax.legend(loc='lower left', fontsize=8, frameon=False)
sm = plt.cm.ScalarMappable(cmap=cmapH); sm.set_array([]); cb = fig.colorbar(sm, ax=axs, shrink=0.7, ticks=[0, 1]); cb.ax.set_yticklabels(['low', 'high'])
cb.set_label('Upazila-mean Hazard Index (relative)')
plt.savefig(os.path.join(FIG, 'fig14_validation_cdmp.png'), dpi=110, bbox_inches='tight'); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for j, s in enumerate(SEAS):
    d = yearly[yearly.season == s]; ax = axs[j]; ax2 = ax.twinx()
    ax.plot(d.year, d.model_smdi, 's-', color='#d95f02', label='downscaled SMDI (model)')
    ax.plot(d.year, d.observed_smdi, 'o--', color='0.4', label='NASA POWER SMDI (observed)')
    ax2.plot(d.year, d.asis_vhi * 100, '^-', color='#1b9e77', label='FAO ASIS VHI')
    ax.axhline(0, color='0.8', lw=0.8); ax.set_ylabel('SMDI (national mean)'); ax2.set_ylabel('VHI (national mean)')
    r = resC[resC.season == s].iloc[0]
    ax.set_title(f'{NAMES[s]} (ASIS {r.asis_season}): r = {r.r_national_model:.2f}', fontsize=11)
    if j == 0:
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='lower left')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig15_validation_vhi.png'), dpi=110); plt.close()
print('done')
