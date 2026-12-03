"""Step 18 - Upazila-level hazard, hazard validation (retained references) and priority upazilas (Objective 3).

1. Hazard Index at upazila level: zonal mean of the 0.05 deg Hazard Index (computed in step 14), five Jenks classes
   per season, agreement of the mean with the zonal 90th percentile  -> fig15_hazard_upazila.png
2. Hazard validation with references that measure the same property (where agricultural drought occurs):
   FAO ASIS historic agricultural drought frequency (points and upazila means) and the INFORM Bangladesh relative
   drought exposure (Kharif for pre-monsoon and monsoon, Rabi for post-monsoon) -> validation_hazard_final.csv,
   fig14_validation_asis.png
3. Priority upazilas: upazilas in the High or Very High risk class; dominant driver = components in the top quartile
   of all upazilas (hazard-, exposure-, vulnerability-led, compound, or none dominant) -> priority_upazilas.csv,
   priority_summary.csv, fig20_priority_upazilas.png
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from osgeo import gdal, ogr
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from common import *
from hazard_tools import jenks_breaks, classify

RK = p('outputs_v3', 'risk'); VAL = p('outputs_v3', 'validation'); FIG = p('outputs_v3', 'figures')
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
U = pd.read_csv(os.path.join(RK, 'risk_upazila.csv'))
labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
cls_cmap = ListedColormap(['#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#b30000']); cls_norm = BoundaryNorm(np.arange(0.5, 6), 5)
hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ['#b30000', '#ec7014', '#fe9929', '#fec44f', '#fff7bc']]

src = ogr.Open(p('validation_data', 'geoBoundaries-BGD-ADM3_simplified.geojson')); geoms = {}
for k, f in enumerate(src.GetLayer(), start=1):
    g = f.GetGeometryRef(); polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == 'MULTIPOLYGON' else [g]
    geoms[k] = [np.array(pg.GetGeometryRef(0).GetPoints())[:, :2] for pg in polys]


def choropleth(ax, values, colour, title, outline=None):
    vals = dict(zip(U.uid, values))
    for k, rings in geoms.items():
        v = vals.get(k, np.nan); c = colour(v) if v == v else '0.88'
        for xy in rings:
            ax.fill(xy[:, 0], xy[:, 1], color=c, lw=0)
            if outline is not None and outline.get(k, False):
                ax.plot(xy[:, 0], xy[:, 1], color='#08306b', lw=0.9)
    ax.set_aspect('equal'); ax.set_xlim(88, 92.7); ax.set_ylim(20.6, 26.7); ax.set_title(title, fontsize=11)


# ================================================================== 1. hazard at upazila level
rows = []
for s in SEAS:
    U[f'Hclass_{s}'] = classify(U[f'H_{s}'].values, jenks_breaks(U[f'H_{s}'].values))
    vh = U[U[f'Hclass_{s}'] == 5].groupby('district').area_km2.sum().sort_values(ascending=False)   # by area, not by number of (city) upazilas
    rows.append(dict(season=NAMES[s], **{lab: int((U[f'Hclass_{s}'] == k).sum()) for k, lab in enumerate(labels, 1)},
                     rho_mean_p90=stats.spearmanr(U[f'H_{s}'], U[f'H90_{s}'])[0],
                     top_districts_very_high='; '.join(vh.index[:5].str.replace('Brahamanbaria', 'Brahmanbaria'))))
hz = pd.DataFrame(rows); hz.to_csv(os.path.join(RK, 'hazard_upazila_summary.csv'), index=False); print(hz.to_string())
U[['uid', 'upazila', 'district'] + [f'H_{s}' for s in SEAS] + [f'Hclass_{s}' for s in SEAS]].to_csv(os.path.join(RK, 'hazard_upazila.csv'), index=False)
fig, axs = plt.subplots(1, 3, figsize=(16, 6.5))
for ax, s in zip(axs, SEAS):
    choropleth(ax, U[f'Hclass_{s}'].values, lambda v: cls_cmap(cls_norm(v)), f'{NAMES[s]} Hazard Index (upazila mean)')
axs[0].legend(hs, labels[::-1], loc='lower left', fontsize=9, frameon=False, title='Hazard class')
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig15_hazard_upazila.png'), dpi=110); plt.close()

# ================================================================== 2. hazard validation (retained references)
g = gdal.Open(p('risk_data', 'upazila_grid_002.tif')); upz = g.ReadAsArray(); gt = g.GetGeoTransform()
hdf = pd.read_csv(p('validation_data', 'asis_hdf.csv'))
for c in [c for c in hdf if c.startswith('hdf_')]:
    hdf.loc[hdf[c] > 100, c] = np.nan
r_ = ((hdf.lat - gt[3]) / gt[5]).astype(int).clip(0, upz.shape[0] - 1); c_ = ((hdf.lon - gt[0]) / gt[1]).astype(int).clip(0, upz.shape[1] - 1)
hdf['uid'] = upz[r_, c_]
A = hdf[hdf.uid > 0].groupby('uid')[[c for c in hdf if c.startswith('hdf_')]].mean()
U = U.merge(A, left_on='uid', right_index=True, how='left')
pts = pd.read_csv(os.path.join(VAL, 'validation_asis_hdf.csv'))
GS = {'pre': 'GS1', 'mon': 'GS2', 'post': 'GS2'}; INF = {'pre': 'inform_drought_kharif', 'mon': 'inform_drought_kharif', 'post': 'inform_drought_rabi'}
val = []
for s in SEAS:
    rec = dict(season=NAMES[s], asis_season=GS[s] + (' (Boro)' if GS[s] == 'GS1' else ' (Aman)'))
    for al in ['AL30', 'AL50']:
        rec[f'rho_points_{al}'] = pts[(pts.season == s) & (pts.asis == f'{GS[s]} {al}')].spearman_H.iloc[0]
        x = U[[f'H_{s}', f'hdf_{GS[s]}_{al}']].dropna(); r, pv = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])
        rec[f'rho_upazila_{al}'] = r; rec[f'p_upazila_{al}'] = pv; rec['n_upazila'] = len(x)
    x = U[[f'H_{s}', INF[s]]].dropna(); r, pv = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])
    rec.update(rho_inform_exposure=r, p_inform_exposure=pv, n_inform=len(x))
    x = U[[f'R_{s}', 'inform_drought_risk']].dropna(); r, pv = stats.spearmanr(x.iloc[:, 0], x.iloc[:, 1])
    rec.update(rho_risk_inform_risk=r, p_risk_inform_risk=pv)
    val.append(rec)
val = pd.DataFrame(val); val.round(4).to_csv(os.path.join(VAL, 'validation_hazard_final.csv'), index=False); print(val.round(3).to_string())
fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
choropleth(axs[0], U.Hclass_pre.values, lambda v: cls_cmap(cls_norm(v)), 'Pre-monsoon Hazard Index (this study)')
axs[0].legend(hs, labels[::-1], loc='lower left', fontsize=8, frameon=False, title='Hazard class')
q = U.hdf_GS1_AL30; bins = [0, 5, 10, 15, 20, 101]
asis_cmap = ListedColormap(['#f7fbff', '#c6dbef', '#6baed6', '#2171b5', '#08306b'])
asis_cls = pd.cut(q, bins, labels=False, include_lowest=True) + 1
choropleth(axs[1], asis_cls.values, lambda v: asis_cmap(int(v) - 1), 'FAO ASIS drought frequency, Boro season\n(≥30% of cropland affected, 1984–2025)')
ha = [plt.Rectangle((0, 0), 1, 1, color=asis_cmap(i)) for i in range(5)][::-1] + [plt.Rectangle((0, 0), 1, 1, color='0.88')]
axs[1].legend(ha, ['≥ 20%', '15–20%', '10–15%', '5–10%', '< 5%', 'no ASIS sample point'], loc='upper right', fontsize=8, frameon=True, framealpha=0.9, title='Frequency of years', title_fontsize=8)
x = U[['H_pre', 'hdf_GS1_AL30']].dropna()
axs[2].scatter(x.H_pre, x.hdf_GS1_AL30, s=8, alpha=0.5, color='#d95f02')
z = np.polyfit(x.H_pre, x.hdf_GS1_AL30, 1); xx = np.linspace(x.H_pre.min(), x.H_pre.max(), 10); axs[2].plot(xx, np.polyval(z, xx), 'k--', lw=1)
axs[2].set_xlabel('Pre-monsoon Hazard Index (upazila mean)'); axs[2].set_ylabel('ASIS drought frequency (%)')
axs[2].set_title(f'Upazilas: Spearman ρ = {val.loc[0, "rho_upazila_AL30"]:.2f} (n = {int(val.loc[0, "n_upazila"])})', fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig14_validation_asis.png'), dpi=110); plt.close()

# ================================================================== 3. priority upazilas (Objective 3)
def rescale(x):
    x = np.asarray(x, float); return 0.1 + 0.9 * (x - x.min()) / (x.max() - x.min())


TYPE_ORDER = ['Compound', 'Hazard-led', 'Exposure-led', 'Vulnerability-led', 'No dominant component']
prio = []
for s in SEAS:
    pct = {k: pd.Series(rescale(v)).rank(pct=True).values for k, v in [('H', U[f'H_{s}']), ('E', U.E), ('V', U.V)]}
    for i in np.where(U[f'class_{s}'] >= 4)[0]:
        top = [k for k in 'HEV' if pct[k][i] >= 0.75]
        t = 'Compound' if len(top) >= 2 else {'H': 'Hazard-led', 'E': 'Exposure-led', 'V': 'Vulnerability-led'}[top[0]] if top else 'No dominant component'
        prio.append(dict(season=NAMES[s], uid=U.uid[i], upazila=U.upazila[i], district=U.district[i], risk_class=labels[U[f'class_{s}'][i] - 1],
                         robust=bool(U[f'robust_{s}'][i]), hazard_pct=pct['H'][i] * 100, exposure_pct=pct['E'][i] * 100,
                         vulnerability_pct=pct['V'][i] * 100, type=t, components_top_quartile='+'.join(top) or '-'))
prio = pd.DataFrame(prio).sort_values(['season', 'robust', 'risk_class'], ascending=[True, False, False])
prio.round(1).to_csv(os.path.join(RK, 'priority_upazilas.csv'), index=False)
summ = prio.groupby(['season', 'type']).size().unstack(fill_value=0).reindex(columns=TYPE_ORDER, fill_value=0).reindex(['Pre-monsoon', 'Monsoon', 'Post-monsoon'])
summ['Total'] = summ.sum(axis=1); summ['Robust hotspots'] = prio.groupby('season').robust.sum().reindex(summ.index)
summ.to_csv(os.path.join(RK, 'priority_summary.csv')); print(summ.to_string())
dist = prio.groupby(['season', 'district']).size().reset_index(name='n').sort_values(['season', 'n'], ascending=[True, False])
dist.to_csv(os.path.join(RK, 'priority_districts.csv'), index=False)
tcol = {'Compound': '#67000d', 'Hazard-led': '#d95f02', 'Exposure-led': '#1b9e77', 'Vulnerability-led': '#7570b3', 'No dominant component': '#bdbdbd'}
fig, axs = plt.subplots(1, 3, figsize=(16, 6.5))
for ax, s in zip(axs, SEAS):
    d = prio[prio.season == NAMES[s]].set_index('uid')
    choropleth(ax, [TYPE_ORDER.index(d.type[u]) if u in d.index else np.nan for u in U.uid],
               lambda v: tcol[TYPE_ORDER[int(v)]], f'{NAMES[s]}: priority upazilas by driver', outline=dict(zip(d.index, d.robust)))
ht = [plt.Rectangle((0, 0), 1, 1, color=tcol[t]) for t in TYPE_ORDER] + [plt.Rectangle((0, 0), 1, 1, color='0.88'), plt.Line2D([], [], color='#08306b')]
axs[0].legend(ht, TYPE_ORDER + ['Not a priority (risk below High)', 'Robust hotspot'], loc='lower left', fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig20_priority_upazilas.png'), dpi=110); plt.close()
print('done')
