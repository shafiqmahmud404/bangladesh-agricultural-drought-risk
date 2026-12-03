"""Step 14 - Exposure, Vulnerability and composite drought Risk at upazila level (Objectives 2 and 3).

Follows Sections 4.8-4.9 of the thesis:
  * each indicator min-max normalised over the upazilas (higher = more exposure / vulnerability)
  * Exposure Index and Vulnerability Index = equally weighted means of their four indicators
  * screening: Spearman correlations between all indicators, VIF within each index, H-E-V correlations
  * Hazard of an upazila = zonal mean of the 0.05 deg Hazard Index (2001-2015) of the season
  * each component rescaled to 0.1-1, Risk = H x E x V, normalised to 0-1, five Jenks classes
  * share of the spatial variance of log(Risk) attributable to each component
  * sensitivity: additive aggregation; entropy and PCA weights; leave-one-indicator-out; rescaling bounds
    0.05 / 0.25; zonal 90th percentile of the hazard; drought threshold -1.5
  * robust hotspots: upazilas classed High or Very High in the baseline and in every variant
  * validation: CDMP II (2013) drought-vulnerable upazilas (AUC) and INFORM Bangladesh drought risk (rank correlation)
Outputs: outputs_v3/risk/*.csv, outputs_v3/risk/risk_upazila.gpkg, outputs_v3/figures/fig16-19*.png
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from osgeo import gdal, ogr
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from common import *
from hazard_tools import jenks_breaks, classify, hazard_components

RD = p('risk_data'); OUT = p('outputs_v3', 'risk'); FIG = p('outputs_v3', 'figures'); os.makedirs(OUT, exist_ok=True)
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
U = pd.read_csv(os.path.join(RD, 'upazila_indicators.csv'))

# ------------------------------------------------------------------ indicators and missing values
U.loc[U.cropland_km2 < 1, 'E_rainfed_share'] = 0.0          # upazilas without cropland: no rain-fed cropland
for c in ['E_rainfed_share', 'literacy']:
    U[c] = U[c].fillna(U.groupby('district')[c].transform('median'))
EXPO = {'E_cropland_share': 'Cropland share', 'E_agri_pop_density': 'Agricultural population density',
        'E_rainfed_share': 'Rain-fed share of cropland', 'E_livestock_tlu_km2': 'Livestock density (TLU/km²)'}
VULN = {'poverty': 'Poverty rate', 'literacy': 'Literacy rate (inverted)', 'safe_water_2011': 'Safe water access (inverted)',
        'female_headed': 'Female-headed households'}
INVERT = {'literacy', 'safe_water_2011', 'water_jmp_2019'}


def mm(x):
    x = np.asarray(x, float); return (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x))


def norm_ind(c):
    v = mm(U[c]); return 1 - v if c in INVERT else v


N = pd.DataFrame({c: norm_ind(c) for c in list(EXPO) + list(VULN) + ['water_jmp_2019']})


def index(cols, w=None):
    X = N[cols].values; w = np.ones(len(cols)) / len(cols) if w is None else np.asarray(w) / np.sum(w)
    return X @ w


U['E'] = index(list(EXPO)); U['V'] = index(list(VULN))

# ------------------------------------------------------------------ screening
ind = list(EXPO) + list(VULN)
rho = N[ind].rank().corr()                 # oriented indicators: higher = more exposure / vulnerability
rho.index = rho.columns = [({**EXPO, **VULN})[c] for c in ind]
rho.round(2).to_csv(os.path.join(OUT, 'indicator_spearman.csv'))


def vif(cols):
    Z = (U[cols] - U[cols].mean()) / U[cols].std(); out = {}
    for c in cols:
        others = [o for o in cols if o != c]
        A = np.column_stack([np.ones(len(Z)), Z[others].values]); b = np.linalg.lstsq(A, Z[c].values, rcond=None)[0]
        r2_ = 1 - np.sum((Z[c].values - A @ b) ** 2) / np.sum((Z[c].values - Z[c].mean()) ** 2)
        out[({**EXPO, **VULN})[c]] = 1 / (1 - r2_)
    return out


vifs = {**vif(list(EXPO)), **vif(list(VULN))}
pd.Series(vifs, name='VIF').round(2).to_csv(os.path.join(OUT, 'indicator_vif.csv'))
off = rho.where(~np.eye(len(rho), dtype=bool)).abs()
print('max |rho| between indicators:', round(off.max().max(), 2), '| max VIF:', round(max(vifs.values()), 2))

# ------------------------------------------------------------------ hazard per upazila (0.05 deg hazard -> 0.002 deg upazila grid)
g = gdal.Open(os.path.join(RD, 'upazila_grid_002.tif')); upz = g.ReadAsArray(); gt002 = g.GetGeoTransform()
NY, NX = upz.shape; bounds = (gt002[0], gt002[3] + NY * gt002[5], gt002[0] + NX * gt002[1], gt002[3])
gt05, prj = geotransform()


def zonal(arr05, stat='mean'):
    src = gdal.GetDriverByName('MEM').Create('', arr05.shape[1], arr05.shape[0], 1, gdal.GDT_Float32)
    src.SetGeoTransform(gt05); src.SetProjection(prj); b = src.GetRasterBand(1)
    b.WriteArray(np.where(np.isfinite(arr05), arr05, -9999)); b.SetNoDataValue(-9999)
    a = gdal.Warp('', src, outputBounds=bounds, xRes=gt002[1], yRes=-gt002[5], resampleAlg='near', format='MEM',
                  srcNodata=-9999, dstNodata=np.nan, outputType=gdal.GDT_Float32).ReadAsArray()
    df = pd.DataFrame({'uid': upz.ravel(), 'v': a.ravel()}); df = df[(df.uid > 0) & np.isfinite(df.v)]
    gb = df.groupby('uid').v
    s = gb.mean() if stat == 'mean' else gb.quantile(0.9)
    return U.uid.map(s).values


def band(cfg, s, b):
    ds = gdal.Open(p('outputs_v3', cfg, f'hazard_{s}_2001_2015.tif')); a = ds.GetRasterBand(b).ReadAsArray().astype(float)
    a[a <= -9999] = np.nan; return a


Z = np.load(p('outputs_v3', 'improved', 'seasonal_smdi_corrected.npz')); iy, ix, bd = Z['iy'], Z['ix'], Z['bd']
for s in SEAS:
    U[f'H_{s}'] = zonal(band('improved', s, 3))
    U[f'H90_{s}'] = zonal(band('improved', s, 3), 'p90')
    yrs = Z[f'{s}_years']; S = Z[f'{s}_smdi'][[y <= (2014 if s == 'post' else 2015) for y in yrs]][:, bd]
    a = np.full(band('improved', s, 3).shape, np.nan); a[iy[bd], ix[bd]] = hazard_components(S, thr=-1.5)[2]
    U[f'H15_{s}'] = zonal(a)
for c in [c for c in U if c.startswith(('H_', 'H90_', 'H15_'))]:     # tiny upazilas without a hazard pixel: district mean
    U[c] = U[c].fillna(U.groupby('district')[c].transform('mean'))


# ------------------------------------------------------------------ risk
def rescale(x, lo=0.1):
    return lo + (1 - lo) * mm(x)


def risk(H, E, V, lo=0.1, rule='product'):
    if rule == 'product':
        return mm(rescale(H, lo) * rescale(E, lo) * rescale(V, lo))
    return mm((mm(H) + mm(E) + mm(V)) / 3)


def agree(c0, c):
    return dict(same=np.mean(c0 == c) * 100, adjacent=np.mean(np.abs(c0 - c) <= 1) * 100,
                vh_retained=np.mean(c[c0 == 5] == 5) * 100 if (c0 == 5).any() else np.nan)


def entropy_w(cols):
    X = N[cols].values + 1e-9; P_ = X / X.sum(0); e = -(P_ * np.log(P_)).sum(0) / np.log(len(X)); d = 1 - e
    return d / d.sum()


def pca_w(cols):
    Zs = (N[cols] - N[cols].mean()) / N[cols].std(); vals, vecs = np.linalg.eigh(np.cov(Zs.values.T))
    l = vecs[:, -1] ** 2; return l / l.sum()


weights_tab = pd.DataFrame({'indicator': [({**EXPO, **VULN})[c] for c in ind],
                            'entropy weight': list(entropy_w(list(EXPO))) + list(entropy_w(list(VULN))),
                            'PCA weight': list(pca_w(list(EXPO))) + list(pca_w(list(VULN)))})
weights_tab.round(3).to_csv(os.path.join(OUT, 'alternative_weights.csv'), index=False)

summary, sens_rows, var_rows = [], [], []
for s in SEAS:
    H = U[f'H_{s}'].values
    R = risk(H, U.E, U.V); br = jenks_breaks(R); C = classify(R, br)
    U[f'R_{s}'] = R; U[f'class_{s}'] = C
    # variance decomposition of log(R) (before the final normalisation)
    lh, le, lv = np.log(rescale(H)), np.log(rescale(U.E)), np.log(rescale(U.V)); lr = lh + le + lv
    var_rows.append(dict(season=NAMES[s], **{k: np.cov(x, lr)[0, 1] / np.var(lr, ddof=1) * 100 for k, x in [('Hazard', lh), ('Exposure', le), ('Vulnerability', lv)]}))
    variants = {
        'Additive (arithmetic mean)': risk(H, U.E, U.V, rule='mean'),
        'Entropy weights': risk(H, index(list(EXPO), entropy_w(list(EXPO))), index(list(VULN), entropy_w(list(VULN)))),
        'PCA weights': risk(H, index(list(EXPO), pca_w(list(EXPO))), index(list(VULN), pca_w(list(VULN)))),
        'Lower bound 0.05': risk(H, U.E, U.V, lo=0.05), 'Lower bound 0.25': risk(H, U.E, U.V, lo=0.25),
        'Hazard: zonal 90th percentile': risk(U[f'H90_{s}'], U.E, U.V),
        'Hazard: drought threshold -1.5': risk(U[f'H15_{s}'], U.E, U.V),
        # (the JMP 2019 water values of the INFORM file are implausible for the Dhaka city thanas, so no
        #  alternative-year data variant is used)
    }
    for c in ind:
        lab = ({**EXPO, **VULN})[c]
        if c in EXPO:
            variants[f'Without {lab}'] = risk(H, index([x for x in EXPO if x != c]), U.V)
        else:
            variants[f'Without {lab}'] = risk(H, U.E, index([x for x in VULN if x != c]))
    high_all = (C >= 4)
    for name, Rv in variants.items():
        Cv = classify(Rv, jenks_breaks(Rv)); high_all &= (Cv >= 4)
        sens_rows.append(dict(season=NAMES[s], variant=name, spearman=stats.spearmanr(R, Rv)[0], **agree(C, Cv)))
    U[f'robust_{s}'] = high_all & (C == 5) | (high_all & (C >= 4))
    U[f'robust_vh_{s}'] = high_all & (C == 5)
    summary.append(dict(season=NAMES[s], **{f'class {k}': int(np.sum(C == k)) for k in range(1, 6)},
                        robust_high_or_vh=int(high_all.sum()), robust_vh=int((high_all & (C == 5)).sum()),
                        rho_H_E=stats.spearmanr(H, U.E)[0], rho_H_V=stats.spearmanr(H, U.V)[0], rho_E_V=stats.spearmanr(U.E, U.V)[0]))
pd.DataFrame(summary).round(3).to_csv(os.path.join(OUT, 'risk_summary.csv'), index=False)
pd.DataFrame(sens_rows).round(2).to_csv(os.path.join(OUT, 'risk_sensitivity.csv'), index=False)
pd.DataFrame(var_rows).round(1).to_csv(os.path.join(OUT, 'risk_variance_shares.csv'), index=False)
print(pd.DataFrame(summary).round(2).to_string()); print(pd.DataFrame(var_rows).round(1).to_string())
sens = pd.DataFrame(sens_rows)
print(sens.groupby('season')[['spearman', 'adjacent', 'vh_retained']].agg(['min', 'median']).round(2).to_string())

# ------------------------------------------------------------------ validation
cd = pd.read_csv(p('outputs_v3', 'validation', 'cdmp_hotspots_matched.csv')).dropna(subset=['uid']).drop_duplicates('uid')
col = {'pre': 'k1', 'mon': 'k2', 'post': 'rabi'}
val = []
for s in SEAS:
    listed = U.uid.isin(cd[cd[col[s]].notna()].uid)
    for name, x in [('Risk Index', U[f'R_{s}']), ('Hazard', U[f'H_{s}']), ('Exposure', U.E), ('Vulnerability', U.V)]:
        u = stats.mannwhitneyu(x[listed], x[~listed], alternative='greater')
        val.append(dict(season=NAMES[s], component=name, AUC_cdmp=u.statistic / (listed.sum() * (~listed).sum()), p=u.pvalue,
                        rho_inform_drought_risk=stats.spearmanr(x, U.inform_drought_risk, nan_policy='omit')[0],
                        rho_inform_drought_exposure=stats.spearmanr(x, U.inform_drought_rabi if s == 'post' else U.inform_drought_kharif, nan_policy='omit')[0]))
val = pd.DataFrame(val); val.round(3).to_csv(os.path.join(OUT, 'risk_validation.csv'), index=False); print(val.round(3).to_string())

# district summaries (area-weighted)
dist = U.groupby('district').apply(lambda d: pd.Series({**{f'R_{s}': np.average(d[f'R_{s}'], weights=d.area_km2) for s in SEAS},
                                                         'E': np.average(d.E, weights=d.area_km2), 'V': np.average(d.V, weights=d.area_km2)}))
dist.round(3).to_csv(os.path.join(OUT, 'risk_district.csv'))
U.to_csv(os.path.join(OUT, 'risk_upazila.csv'), index=False)

# ------------------------------------------------------------------ figures
src = ogr.Open(p('validation_data', 'geoBoundaries-BGD-ADM3_simplified.geojson')); lyr = src.GetLayer(); geoms = {}
for k, f in enumerate(lyr, start=1):
    gg = f.GetGeometryRef(); polys = [gg.GetGeometryRef(i) for i in range(gg.GetGeometryCount())] if gg.GetGeometryName() == 'MULTIPOLYGON' else [gg]
    geoms[k] = [np.array(pg.GetGeometryRef(0).GetPoints())[:, :2] for pg in polys]


def choropleth(ax, values, cmap, norm=None, title='', outline=None):
    vals = dict(zip(U.uid, values))
    for k, rings in geoms.items():
        v = vals.get(k, np.nan)
        col_ = cmap(norm(v)) if (norm is not None and np.isfinite(v)) else (cmap(v) if np.isfinite(v) else '0.9')
        for xy in rings:
            ax.fill(xy[:, 0], xy[:, 1], color=col_, lw=0)
            if outline is not None and outline.get(k, False):
                ax.plot(xy[:, 0], xy[:, 1], color='#08306b', lw=0.9)
    ax.set_aspect('equal'); ax.set_xlim(88, 92.7); ax.set_ylim(20.6, 26.7); ax.set_title(title, fontsize=11)


cls_cmap = ListedColormap(['#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#b30000']); cls_norm = BoundaryNorm(np.arange(0.5, 6), 5)
labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
# Fig 16: the eight indicators, five quantile classes, legend with the actual value ranges and units
UNIT = {'E_cropland_share': ('Cropland (% of area)', 100), 'E_agri_pop_density': ('Agricultural workers per km²', 1),
        'E_rainfed_share': ('Rain-fed cropland (%)', 100), 'E_livestock_tlu_km2': ('Livestock (TLU per km²)', 1),
        'poverty': ('Poverty rate (%)', 1), 'literacy': ('Adult literacy rate (%)', 1),
        'safe_water_2011': ('Households with safe water (%)', 1), 'female_headed': ('Female-headed households (%)', 1)}
fig, axs = plt.subplots(2, 4, figsize=(18, 11))
for ax, c in zip(axs.ravel(), ind):
    lab, scale = UNIT[c]; x = U[c].values * scale
    edges = np.unique(np.nanpercentile(x, [0, 20, 40, 60, 80, 100]))
    k = np.clip(np.searchsorted(edges[1:-1], x, side='right'), 0, len(edges) - 2)       # class 0..4 (low..high value)
    risky = (len(edges) - 2) - k if c in INVERT else k                                   # colour: darker = higher exposure / vulnerability
    cmap5 = plt.get_cmap('YlOrRd', len(edges) - 1)
    choropleth(ax, risky.astype(float), lambda v: cmap5(int(v)), title=({**EXPO, **VULN})[c] + (' (exposure)' if c in EXPO else ' (vulnerability)'))
    fmt = (lambda v: f'{v:.0f}') if np.nanmax(x) > 20 else (lambda v: f'{v:.1f}')
    names = [f'{fmt(edges[i])}–{fmt(edges[i + 1])}' for i in range(len(edges) - 1)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap5(int(((len(edges) - 2) - i) if c in INVERT else i))) for i in range(len(edges) - 1)]
    ax.legend(handles[::-1], names[::-1], title=lab, loc='upper right', fontsize=7.5, title_fontsize=8, frameon=True, framealpha=0.9)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig16_indicators.png'), dpi=100); plt.close()
# Fig 17: Exposure and Vulnerability Index
fig, axs = plt.subplots(1, 2, figsize=(11, 6.5))
for ax, (k, t) in zip(axs, [('E', 'Exposure Index'), ('V', 'Vulnerability Index')]):
    Cx = classify(U[k].values, jenks_breaks(U[k].values))
    choropleth(ax, Cx, cls_cmap, cls_norm, title=t + ' (Jenks classes)')
hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ['#b30000', '#ec7014', '#fe9929', '#fec44f', '#fff7bc']]
axs[1].legend(hs, labels[::-1], loc='lower left', fontsize=9, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig17_exposure_vulnerability.png'), dpi=110); plt.close()
# Fig 18: Risk classes per season, robust hotspots outlined
fig, axs = plt.subplots(1, 3, figsize=(16, 6.5))
for ax, s in zip(axs, SEAS):
    choropleth(ax, U[f'class_{s}'].values, cls_cmap, cls_norm, title=f'{NAMES[s]} drought risk', outline=dict(zip(U.uid, U[f'robust_{s}'])))
axs[0].legend(hs + [plt.Line2D([], [], color='#08306b', lw=1.2)], labels[::-1] + ['robust hotspot'], loc='lower left', fontsize=9, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig18_risk_classes.png'), dpi=110); plt.close()
# Fig 19: variance shares
vr = pd.DataFrame(var_rows).set_index('season')
vr.plot(kind='bar', stacked=True, figsize=(7, 4), color=['#d95f02', '#7570b3', '#1b9e77'])
plt.ylabel('% of the spatial variance of log(Risk)'); plt.xticks(rotation=0); plt.title('Contribution of hazard, exposure and vulnerability')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig19_risk_variance.png'), dpi=110); plt.close()
print('done')
