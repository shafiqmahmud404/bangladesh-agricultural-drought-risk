"""Redrawn upazila maps and charts for report v5 (same data as scripts 14 and 18, new layout and colours).

* Exposure indicators (4 maps) and vulnerability indicators (4 maps): one page each.
* Exposure Index and Vulnerability Index: one page each.
* Drought Risk Index: one page per season.
* Figure 19: grouped bars with the legend outside the plot.
* Figure 20 (priority upazilas): non-priority upazilas in grey instead of near-white.
* Figures 14 and 15: the same five-class palette, which now starts with a clearly visible yellow.
Every map has a graticule, a north arrow and a scale bar, like the 0.05 deg hazard maps (Figures 9-11).
Run after 14_risk.py and 18_hazard_upazila_validation_priority.py.
"""
import os
import numpy as np, pandas as pd
from osgeo import ogr, gdal
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import p
from hazard_tools import jenks_breaks, classify
from maptools import compass

gdal.UseExceptions()
RK = p('outputs_v3', 'risk'); FIG = p('outputs_v3', 'figures'); VAL = p('outputs_v3', 'validation')
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
U = pd.read_csv(os.path.join(RK, 'risk_upazila.csv'))
LABELS = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
# five classes: starts with a visible yellow (not off-white) and ends in dark red
PAL5 = ['#f6dd6e', '#f6ad45', '#ec7a2f', '#d1452a', '#8e1520']
DPI = 300
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})


def rings(path):
    src = ogr.Open(path); out = {}
    for k, f in enumerate(src.GetLayer(), start=1):
        g = f.GetGeometryRef()
        polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == 'MULTIPOLYGON' else [g]
        out[k] = [np.array(pg.GetGeometryRef(0).GetPoints())[:, :2] for pg in polys]
    return out


UPZ = rings(p('validation_data', 'geoBoundaries-BGD-ADM3_simplified.geojson'))
DIS = rings(p('validation_data', 'geoBoundaries-BGD-ADM2_simplified.geojson'))
DIS_LINES = [xy for rr in DIS.values() for xy in rr]


def choropleth(ax, colours, outline=None, edge='white', lw=0.12):
    """colours: dict uid -> colour (missing uids drawn in light grey)."""
    polys, cols = [], []
    for k, rr in UPZ.items():
        for xy in rr:
            polys.append(xy); cols.append(colours.get(k, '#d9d9d9'))
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=edge, linewidths=lw))
    ax.add_collection(PolyCollection(DIS_LINES, facecolors='none', edgecolors='#5a5a5a', linewidths=0.35))
    if outline:
        ol = [xy for k in outline for xy in UPZ.get(k, [])]
        ax.add_collection(PolyCollection(ol, facecolors='none', edgecolors='#08306b', linewidths=1.1))


def frame(ax, title, small=False):
    ax.set_xlim(87.85, 92.75); ax.set_ylim(19.75, 26.7); ax.set_aspect('equal')
    ax.set_xticks(range(88, 93)); ax.set_yticks(range(20, 27))
    ax.set_xticklabels([f'{v}°E' for v in range(88, 93)], fontsize=6 if small else 8)
    ax.set_yticklabels([f'{v}°N' for v in range(20, 27)], fontsize=6 if small else 8)
    ax.grid(color='#d0d0d0', lw=0.4); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9 if small else 12, family='DejaVu Serif', pad=4)
    # compass rose (same style as the study area map)
    compass(ax, 92.2, 26.02, 0.36, fontsize=6 if small else 9, lw=0.5 if small else 0.8)
    # scale bar (1 deg of longitude at 23.5 N = 102 km)
    x0, y0, km = 90.75, 20.05, 100 / 102.0
    ax.plot([x0, x0 + km], [y0, y0], color='k', lw=1.2 if small else 1.6, solid_capstyle='butt')
    ax.plot([x0, x0 + km / 2], [y0, y0], color='white', lw=0.6 if small else 0.8, solid_capstyle='butt')
    for xx, t in [(x0, '0'), (x0 + km / 2, '50'), (x0 + km, '100 km')]:
        ax.text(xx, y0 + 0.12, t, ha='center', fontsize=5.5 if small else 7)


def class_colours(cls):
    return {u: PAL5[int(c) - 1] for u, c in zip(U.uid, cls) if np.isfinite(c)}


def class_legend(ax, title, extra=None, small=False, loc='lower left'):
    h = [Patch(facecolor=c, edgecolor='#666', lw=0.3) for c in PAL5[::-1]]
    l = LABELS[::-1]
    if extra:
        h += [e[0] for e in extra]; l += [e[1] for e in extra]
    ax.legend(h, l, title=title, loc=loc, fontsize=6 if small else 8, title_fontsize=6.5 if small else 8.5,
              frameon=True, framealpha=0.95, edgecolor='#999')


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=DPI, bbox_inches='tight', pad_inches=0.05, facecolor='white')
    plt.close(fig); print('saved', name)


# ------------------------------------------------ indicators: 2 x 2 per page
UNIT = {'E_cropland_share': ('Cropland share', 'Cropland (% of area)', 100),
        'E_agri_pop_density': ('Agricultural population density', 'Agricultural workers per km²', 1),
        'E_rainfed_share': ('Rain-fed share of cropland', 'Rain-fed cropland (%)', 100),
        'E_livestock_tlu_km2': ('Livestock density', 'Livestock (TLU per km²)', 1),
        'poverty': ('Poverty rate', 'Poverty rate (%)', 1),
        'literacy': ('Adult literacy rate (inverted)', 'Adult literacy rate (%)', 1),
        'safe_water_2011': ('Safe water access (inverted)', 'Households with safe water (%)', 1),
        'female_headed': ('Female-headed households', 'Female-headed households (%)', 1)}
INVERT = {'literacy', 'safe_water_2011'}


def indicator_page(cols, letters, name):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 8.9))
    for ax, c, let in zip(axs.ravel(), cols, letters):
        title, lab, scale = UNIT[c]; x = U[c].values * scale
        edges = np.unique(np.nanpercentile(x, [0, 20, 40, 60, 80, 100]))
        k = np.clip(np.searchsorted(edges[1:-1], x, side='right'), 0, len(edges) - 2)
        n = len(edges) - 1
        risky = (n - 1) - k if c in INVERT else k                       # colour index: higher = more exposure/vulnerability
        pal = PAL5 if n == 5 else [PAL5[int(round(i))] for i in np.linspace(0, 4, n)]
        choropleth(ax, {u: pal[int(r)] for u, r in zip(U.uid, risky) if np.isfinite(x[list(U.uid).index(u)])})
        frame(ax, f'({let}) {title}', small=True)
        fmt = (lambda v: f'{v:.0f}') if np.nanmax(x) > 20 else (lambda v: f'{v:.1f}')
        names = [f'{fmt(edges[i])}–{fmt(edges[i + 1])}' for i in range(n)]
        hs = [Patch(facecolor=pal[(n - 1) - i if c in INVERT else i], edgecolor='#666', lw=0.3) for i in range(n)]
        ax.legend(hs[::-1], names[::-1], title=lab, loc='lower left', fontsize=5.8, title_fontsize=6,
                  frameon=True, framealpha=0.95, edgecolor='#999')
    plt.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, name)


indicator_page(['E_cropland_share', 'E_agri_pop_density', 'E_rainfed_share', 'E_livestock_tlu_km2'], 'abcd',
               'fig16a_exposure_indicators.png')
indicator_page(['poverty', 'literacy', 'safe_water_2011', 'female_headed'], 'abcd',
               'fig16b_vulnerability_indicators.png')

# ------------------------------------------------ one map per page
def single(cls, title, legend_title, name, outline=None, extra=None):
    fig, ax = plt.subplots(figsize=(6.4, 8.3))
    choropleth(ax, class_colours(cls), outline=outline, lw=0.2)
    frame(ax, title)
    class_legend(ax, legend_title, extra=extra)
    save(fig, name)


for k, t, f in [('E', 'Exposure Index', 'fig17a_exposure_index.png'),
                ('V', 'Vulnerability Index', 'fig17b_vulnerability_index.png')]:
    single(classify(U[k].values, jenks_breaks(U[k].values)), t, t + ' (Jenks classes)', f)

for s in SEAS:
    rob = set(U.uid[U[f'robust_{s}'].astype(bool)])
    single(U[f'class_{s}'].values, f'{NAMES[s]} Drought Risk Index', 'Risk class', f'fig18_risk_{s}.png', outline=rob,
           extra=[(Line2D([], [], color='#08306b', lw=1.6), 'Stable hotspot (High or Very\nHigh in all 14 variants)')])

# ------------------------------------------------ Figure 19: grouped bars
vr = pd.read_csv(os.path.join(RK, 'risk_variance_shares.csv')).set_index('season')
fig, ax = plt.subplots(figsize=(6.4, 3.6))
comp = [('Hazard', '#c8553d'), ('Exposure', '#2a7f8f'), ('Vulnerability', '#7b5ea7')]
x = np.arange(len(vr)); w = 0.26
for i, (c, col) in enumerate(comp):
    b = ax.bar(x + (i - 1) * w, vr[c], width=w, color=col, label=c, edgecolor='white', lw=0.5)
    for xx, v in zip(x + (i - 1) * w, vr[c]):
        ax.text(xx, v + (1.5 if v >= 0 else -1.5), f'{v:.0f}%', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
ax.axhline(0, color='k', lw=0.7)
ax.set_xticks(x); ax.set_xticklabels(vr.index, fontsize=9)
ax.set_ylabel('Share of the spatial variance\nof log(Risk Index) (%)', fontsize=9)
ax.set_ylim(-8, 78)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.grid(axis='y', color='#e3e3e3', lw=0.6); ax.set_axisbelow(True)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
save(fig, 'fig19_risk_variance_v5.png')

# ------------------------------------------------ Figure 20: priority upazilas, 2 x 2 page (3 maps + legend)
prio = pd.read_csv(os.path.join(RK, 'priority_upazilas.csv'))
TYPES = ['Compound', 'Hazard-led', 'Exposure-led', 'Vulnerability-led', 'No dominant component']
TCOL = {'Compound': '#8e1520', 'Hazard-led': '#ec7a2f', 'Exposure-led': '#2a9d8f', 'Vulnerability-led': '#6a51a3',
        'No dominant component': '#8c8c8c'}
NONPRIO = '#ece6d3'
fig, axs = plt.subplots(2, 2, figsize=(6.6, 8.9))
for ax, s, let in zip(axs.ravel()[:3], SEAS, 'abc'):
    d = prio[prio.season == NAMES[s]]
    col = {u: NONPRIO for u in U.uid}; col.update({u: TCOL[t] for u, t in zip(d.uid, d.type)})
    choropleth(ax, col, outline=set(d.uid[d.robust]), edge='#bdb5a0', lw=0.15)
    frame(ax, f'({let}) {NAMES[s]}', small=True)
lax = axs.ravel()[3]; lax.axis('off')
h = [Patch(facecolor=TCOL[t], edgecolor='#666', lw=0.3) for t in TYPES] + \
    [Patch(facecolor=NONPRIO, edgecolor='#999', lw=0.5), Line2D([], [], color='#08306b', lw=1.6)]
lax.legend(h, ['Compound (two or three\ndominant components)', 'Hazard-led', 'Exposure-led', 'Vulnerability-led',
               'No dominant component', 'Not a priority upazila\n(risk below High)', 'First priority (stable hotspot)'],
           title='Priority upazilas (risk High or Very High)\nby dominant risk driver', loc='center', fontsize=8,
           title_fontsize=8.5, frameon=False, labelspacing=1.0)
plt.tight_layout(h_pad=1.2, w_pad=0.8)
save(fig, 'fig20_priority_upazilas_v5.png')

# ------------------------------------------------ Figure 15: upazila hazard with the new palette (2 x 2 page)
fig, axs = plt.subplots(2, 2, figsize=(6.6, 8.9))
for ax, s, let in zip(axs.ravel()[:3], SEAS, 'abc'):
    choropleth(ax, class_colours(classify(U[f'H_{s}'].values, jenks_breaks(U[f'H_{s}'].values))))
    frame(ax, f'({let}) {NAMES[s]}', small=True)
lax = axs.ravel()[3]; lax.axis('off')
lax.legend([Patch(facecolor=c, edgecolor='#666', lw=0.3) for c in PAL5[::-1]], LABELS[::-1],
           title='Hazard Index class\n(upazila mean, Jenks)', loc='center', fontsize=9, title_fontsize=9, frameon=False,
           labelspacing=1.0)
plt.tight_layout(h_pad=1.2, w_pad=0.8)
save(fig, 'fig15_hazard_upazila_v5.png')

# ------------------------------------------------ Figure 14: validation with ASIS, new palette
g = gdal.Open(p('risk_data', 'upazila_grid_002.tif')); upz = g.ReadAsArray(); gt = g.GetGeoTransform()
hdf = pd.read_csv(p('validation_data', 'asis_hdf.csv'))
for c in [c for c in hdf if c.startswith('hdf_')]:
    hdf.loc[hdf[c] > 100, c] = np.nan
r_ = ((hdf.lat - gt[3]) / gt[5]).astype(int).clip(0, upz.shape[0] - 1); c_ = ((hdf.lon - gt[0]) / gt[1]).astype(int).clip(0, upz.shape[1] - 1)
hdf['uid'] = upz[r_, c_]
A = hdf[hdf.uid > 0].groupby('uid')[[c for c in hdf if c.startswith('hdf_')]].mean()
U2 = U.merge(A, left_on='uid', right_index=True, how='left')
fig = plt.figure(figsize=(6.6, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.75])
a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
choropleth(a0, class_colours(classify(U.H_pre.values, jenks_breaks(U.H_pre.values))))
frame(a0, '(a) Pre-monsoon Hazard Index', small=True); class_legend(a0, 'Hazard class', small=True)
BLUES = ['#d6e6f4', '#a6cbe3', '#5fa2ce', '#2a6fb0', '#0b3c78']
q = U2.hdf_GS1_AL30; cls = pd.cut(q, [0, 5, 10, 15, 20, 101], labels=False, include_lowest=True)
choropleth(a1, {u: BLUES[int(v)] for u, v in zip(U2.uid, cls) if v == v}, edge='white')
frame(a1, '(b) FAO ASIS drought frequency, Boro', small=True)
a1.legend([Patch(facecolor=c, edgecolor='#666', lw=0.3) for c in BLUES[::-1]] + [Patch(facecolor='#d9d9d9')],
          ['≥ 20%', '15–20%', '10–15%', '5–10%', '< 5%', 'no ASIS point'], title='Share of years', loc='lower left',
          fontsize=6, title_fontsize=6.5, frameon=True, framealpha=0.95, edgecolor='#999')
x = U2[['H_pre', 'hdf_GS1_AL30']].dropna(); rho = stats.spearmanr(x.H_pre, x.hdf_GS1_AL30)[0]
a2.scatter(x.H_pre, x.hdf_GS1_AL30, s=9, alpha=0.55, color='#c8553d', edgecolor='none')
zz = np.polyfit(x.H_pre, x.hdf_GS1_AL30, 1); xx = np.linspace(x.H_pre.min(), x.H_pre.max(), 10)
a2.plot(xx, np.polyval(zz, xx), 'k--', lw=1)
a2.set_xlabel('Pre-monsoon Hazard Index (upazila mean)'); a2.set_ylabel('ASIS drought frequency (%)')
a2.set_title(f'(c) Upazilas: Spearman ρ = {rho:.2f} (n = {len(x)})', fontsize=9, family='DejaVu Serif')
for sp in ['top', 'right']:
    a2.spines[sp].set_visible(False)
plt.tight_layout(h_pad=1.0)
save(fig, 'fig14_validation_asis_v5.png')
print('done')
