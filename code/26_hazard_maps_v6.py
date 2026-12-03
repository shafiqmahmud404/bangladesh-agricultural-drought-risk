"""Hazard maps of Figures 8-13 redrawn with the compass rose of the study area map (same data and layout as 04_figures_and_shap.py;
SHAP and Figure 4 are not recomputed). Outputs: outputs_v3/figures/fig08..fig13 (same file names)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from common import *
from hazard_tools import *
from maptools import compass

CFG = 'improved'
OUT = p('outputs_v3', CFG); FIG = p('outputs_v3', 'figures')
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
gt, _ = geotransform(); extent = [gt[0], gt[0] + 100 * gt[1], gt[3] + 125 * gt[5], gt[3]]


def outline(ax):
    ds = gdal.OpenEx(p('bangladesh.geojson'))
    for f in ds.GetLayer():
        g = f.GetGeometryRef()
        polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == 'MULTIPOLYGON' else [g]
        for pg in polys:
            xy = np.array(pg.GetGeometryRef(0).GetPoints())
            ax.plot(xy[:, 0], xy[:, 1], color='0.35', lw=0.4)


def band(s, period, b):
    ds = gdal.Open(os.path.join(OUT, f'hazard_{s}_{period}.tif'))
    a = ds.GetRasterBand(b).ReadAsArray().astype(float); a[a <= -9999] = np.nan
    return a


cls_cmap = ListedColormap(['#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#b30000']); cls_norm = BoundaryNorm(np.arange(0.5, 6), 5)
labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']

# ------------------------------------------------------------------ Figure 8
fig, axs = plt.subplots(3, 3, figsize=(14.68, 14.89))
for i, s in enumerate(SEAS):
    for j, (b, title) in enumerate([(1, 'drought frequency'), (2, 'severity (mean |SMDI|)'), (4, 'Hazard class (Jenks)')]):
        a = band(s, '2001_2015', b); ax = axs[i, j]
        if b == 4:
            im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=cls_norm)
            cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
        else:
            im = ax.imshow(a, extent=extent, cmap='YlOrRd'); plt.colorbar(im, ax=ax, shrink=0.6)
        ax.set_title(f'{s}: {title}'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
        compass(ax, 92.45, 26.1, 0.33, fontsize=7, lw=0.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig08_components.png'), dpi=150); plt.close()

# ------------------------------------------------------------------ Figures 9-11
for k, s in enumerate(SEAS):
    a = band(s, '2001_2015', 4)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(a, extent=extent, cmap=ListedColormap(['#1a7a1a', '#7ab317', '#f2f230', '#ffb020', '#ff4020']), norm=cls_norm)
    outline(ax)
    ax.set_xlim(87.9, 93.0); ax.set_ylim(20.5, 26.75); ax.grid(color='0.85', lw=0.5)
    ax.set_xticks(range(88, 94)); ax.set_xticklabels([f'{x}°' for x in range(88, 94)])
    ax.set_yticks(range(21, 27)); ax.set_yticklabels([f'{y}°' for y in range(21, 27)])
    ax.set_title(f'Drought Hazard Index class for the {NAMES[s]} Season', fontsize=15, family='serif')
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ['#ff4020', '#ffb020', '#f2f230', '#7ab317', '#1a7a1a']]
    ax.legend(hs, labels[::-1], loc='lower left', fontsize=11, frameon=False)
    km_deg = 111.32 * np.cos(np.radians(23.5)); x0 = 89.4
    ax.plot([x0, x0 + 200 / km_deg], [21.0, 21.0], 'k-', lw=1.5)
    for kk in [0, 50, 100, 200]:
        ax.plot([x0 + kk / km_deg] * 2, [21.0, 21.07], 'k-', lw=1); ax.text(x0 + kk / km_deg, 21.1, str(kk), ha='center', fontsize=8)
    ax.text(x0 + 200 / km_deg + 0.1, 21.1, 'Kilometers', fontsize=8)
    compass(ax, 92.45, 26.05, 0.38, fontsize=12, lw=0.9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f'fig{9 + k:02d}_class_{s}.jpg'), dpi=300); plt.close()

# ------------------------------------------------------------------ Figure 12
Z = np.load(os.path.join(OUT, 'seasonal_smdi_corrected.npz'))
iy, ix, bd = Z['iy'], Z['ix'], Z['bd']
fig, axs = plt.subplots(3, 3, figsize=(13.7, 14.89))
for i, s in enumerate(SEAS):
    yrs = Z[f'{s}_years']; S = Z[f'{s}_smdi'][[y <= (2014 if s == 'post' else 2015) for y in yrs]][:, bd]
    fr, sv, H, mag = hazard_components(S)
    for j, (name, h) in enumerate([('mean (adopted)', H), ('product', minmax(fr) * minmax(sv)), ('frequency only', fr)]):
        a = np.full((125, 100), np.nan); a[iy[bd], ix[bd]] = classify(h, jenks_breaks(h))
        ax = axs[i, j]; im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=cls_norm)
        ax.set_title(f'{s}: {name}'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
        cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
        compass(ax, 92.45, 26.1, 0.33, fontsize=7, lw=0.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig12_sensitivity.png'), dpi=150); plt.close()

# ------------------------------------------------------------------ Figure 13
fig, axs = plt.subplots(2, 3, figsize=(14.5, 10.5))
p_norm = BoundaryNorm([0, 0.1, 0.25, 0.5, 0.75, 1.0001], 5)
p_labels = ['< 0.10', '0.10–0.25', '0.25–0.50', '0.50–0.75', '≥ 0.75 (stable)']
for j, s in enumerate(SEAS):
    pv = np.load(os.path.join(OUT, f'p_veryhigh_{s}_2001_2015.npy'))
    a = np.full((125, 100), np.nan); a[iy[bd], ix[bd]] = pv
    ax = axs[0, j]; im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=p_norm, interpolation='nearest'); outline(ax)
    ax.set_title(f'{NAMES[s]}: P(classed Very High)'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
    cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=[0.05, 0.175, 0.375, 0.625, 0.875]); cb.ax.set_yticklabels(p_labels)
    compass(ax, 92.45, 26.1, 0.33, fontsize=7, lw=0.5)
    a = band(s, '2001_2025', 4); ax = axs[1, j]; im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=cls_norm); outline(ax)
    ax.set_title(f'{NAMES[s]}: class, 2001–2025'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
    cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
    compass(ax, 92.45, 26.1, 0.33, fontsize=7, lw=0.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig13_robustness_2025.png'), dpi=150); plt.close()
print('figures 8-13 redrawn')
