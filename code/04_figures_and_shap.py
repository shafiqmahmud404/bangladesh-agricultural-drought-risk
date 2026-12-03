"""Step 4 - Figures for the thesis (adopted 'improved' configuration) and SHAP analysis.

Figure 4  LOYO observed vs predicted + Bangladesh-mean seasonal SMDI by year
Fig. 5-7  SHAP summary plots (TreeExplainer, 400 random cell-months per season)
Figure 8  frequency, severity, hazard class per season (2001-2015)
Fig. 9-11 hazard class maps per season
Figure 12 hazard class with the mean rule, the product rule and frequency only
New       robustness of the 'Very High' class (year bootstrap) and 2001-2025 extension
Outputs: outputs_v3/figures/*.png|jpg, outputs_v3/shap_importance.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import spearmanr
from common import *
from hazard_tools import *

CFG = 'improved'
OUT = p('outputs_v3', CFG); FIG = p('outputs_v3', 'figures'); os.makedirs(FIG, exist_ok=True)
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
gt, _ = geotransform(); extent = [gt[0], gt[0] + 100 * gt[1], gt[3] + 125 * gt[5], gt[3]]
mask = bd_mask()


def outline(ax):
    try:
        ds = gdal.OpenEx(p('bangladesh.geojson'))
        lyr = ds.GetLayer()
        for f in lyr:
            g = f.GetGeometryRef()
            polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == 'MULTIPOLYGON' else [g]
            for pg in polys:
                r = pg.GetGeometryRef(0); xy = np.array(r.GetPoints())
                ax.plot(xy[:, 0], xy[:, 1], color='0.35', lw=0.4)
    except Exception as e:
        print('outline skipped', e)


def band(s, period, b):
    ds = gdal.Open(os.path.join(OUT, f'hazard_{s}_{period}.tif'))
    a = ds.GetRasterBand(b).ReadAsArray().astype(float); a[a <= -9999] = np.nan
    return a


# ------------------------------------------------------------------ Figure 4
lp = pd.read_csv(p('outputs_v3', 'loyo_predictions_final.csv'))
col = 'loyo::B'                     # adopted model (seasonal RF, 25 predictors)
fig, axs = plt.subplots(2, 3, figsize=(14.81, 7.9))
for j, s in enumerate(SEAS):
    d = lp[lp.season == s]
    ax = axs[0, j]; ax.scatter(d.smdi, d[col], s=5, alpha=0.35); ax.plot([-4, 4], [-4, 4], 'k--')
    ax.set_title(f'{s}: observed vs predicted (LOYO)'); ax.set_xlabel('observed'); ax.set_ylabel('predicted')
    yy = d.groupby('season_year')[['smdi', col]].mean()
    ax = axs[1, j]; ax.plot(yy.index, yy.smdi, 'o-', label='observed'); ax.plot(yy.index, yy[col], 's--', label='predicted')
    ax.set_title(f'{s}: Bangladesh-mean by year'); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig04_loyo.png'), dpi=100); plt.close()

# ------------------------------------------------------------------ Figures 5-7 SHAP
import shap
tab = pd.read_csv(p('outputs_v3', 'cell_table.csv'))
M = joblib.load(os.path.join(OUT, 'rf_models.joblib')); feats = M['features']
imp_rows = []
for k, s in enumerate(SEAS):
    pipe = M['models'][s]
    d = tab[tab.season == s].sample(n=400, random_state=42)
    X = pd.DataFrame(pipe[0].transform(d[feats]), columns=feats)
    sv = shap.TreeExplainer(pipe[-1]).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    for r, (f, v) in enumerate(imp.items()):
        imp_rows.append(dict(season=s, rank=r + 1, predictor=f, mean_abs_shap=v))
    plt.figure()
    shap.summary_plot(sv, X, show=False, plot_size=(7.61, 8.59), max_display=20)
    plt.title(f'SHAP summary - {NAMES[s]} RF model'); plt.tight_layout()
    plt.savefig(os.path.join(FIG, f'fig{5 + k:02d}_shap_{s}.png'), dpi=100); plt.close()
pd.DataFrame(imp_rows).to_csv(p('outputs_v3', 'shap_importance.csv'), index=False)

# ------------------------------------------------------------------ Figure 8
cls_cmap = ListedColormap(['#fff7bc', '#fec44f', '#fe9929', '#ec7014', '#b30000']); cls_norm = BoundaryNorm(np.arange(0.5, 6), 5)
labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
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
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig08_components.png'), dpi=100); plt.close()

# ------------------------------------------------------------------ Figures 9-11 class maps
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
    # scale bar (200 km at 23.5N) and north arrow
    km_deg = 111.32 * np.cos(np.radians(23.5)); x0 = 89.4
    ax.plot([x0, x0 + 200 / km_deg], [21.0, 21.0], 'k-', lw=1.5)
    for kk in [0, 50, 100, 200]:
        ax.plot([x0 + kk / km_deg] * 2, [21.0, 21.07], 'k-', lw=1); ax.text(x0 + kk / km_deg, 21.1, str(kk), ha='center', fontsize=8)
    ax.text(x0 + 200 / km_deg + 0.05, 21.1, 'Kilometers', fontsize=8)
    ax.annotate('N', xy=(92.5, 26.4), xytext=(92.5, 25.9), ha='center', fontsize=13, arrowprops=dict(arrowstyle='-|>', lw=1.5))
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f'fig{9 + k:02d}_class_{s}.jpg'), dpi=300); plt.close()

# ------------------------------------------------------------------ Figure 12 + Table 12 (sensitivity)
Z = np.load(os.path.join(OUT, 'seasonal_smdi_corrected.npz'))
iy, ix, bd = Z['iy'], Z['ix'], Z['bd']
sens = []
fig, axs = plt.subplots(3, 3, figsize=(13.7, 14.89))
for i, s in enumerate(SEAS):
    yrs = Z[f'{s}_years']; S = Z[f'{s}_smdi'][[y <= (2014 if s == 'post' else 2015) for y in yrs]][:, bd]
    fr, sv, H, mag = hazard_components(S)
    c0 = classify(H, jenks_breaks(H))
    # (the exact Fisher-Jenks used here is deterministic, so a 'repeated classification' row is not needed)
    variants = {'Product': minmax(fr) * minmax(sv), 'Frequency only': fr, 'Severity only': sv}
    for name, h in variants.items():
        c = classify(h, jenks_breaks(h))
        sens.append(dict(season=s, rule=name, spearman=spearmanr(h, H)[0], same=np.mean(c == c0) * 100,
                         adjacent=np.mean(np.abs(c - c0) <= 1) * 100, vh_retained=np.mean(c[c0 == 5] == 5) * 100,
                         kappa_w=None))
        # quadratic-weighted kappa
        k = 5; O = np.zeros((k, k))
        for a_, b_ in zip(c0, c): O[a_ - 1, b_ - 1] += 1
        Wm = np.array([[(i_ - j_) ** 2 for j_ in range(k)] for i_ in range(k)]) / (k - 1) ** 2
        E = np.outer(O.sum(1), O.sum(0)) / O.sum()
        sens[-1]['kappa_w'] = 1 - (Wm * O).sum() / (Wm * E).sum()
    for j, (name, h) in enumerate([('mean (adopted)', H), ('product', minmax(fr) * minmax(sv)), ('frequency only', fr)]):
        a = np.full((125, 100), np.nan); a[iy[bd], ix[bd]] = classify(h, jenks_breaks(h))
        ax = axs[i, j]; im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=cls_norm)
        ax.set_title(f'{s}: {name}'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
        cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig12_sensitivity.png'), dpi=100); plt.close()
pd.DataFrame(sens).round(3).to_csv(p('outputs_v3', 'hazard_sensitivity.csv'), index=False)

# ------------------------------------------------------------------ New figure: robustness + 25-year record
fig, axs = plt.subplots(2, 3, figsize=(14.5, 10.5))
p_bounds = [0, 0.1, 0.25, 0.5, 0.75, 1.0001]
p_cmap = cls_cmap                     # same yellow-to-dark-red palette as the hazard class maps below
p_norm = BoundaryNorm(p_bounds, 5)
p_labels = ['< 0.10', '0.10–0.25', '0.25–0.50', '0.50–0.75', '≥ 0.75 (robust)']
for j, s in enumerate(SEAS):
    pv = np.load(os.path.join(OUT, f'p_veryhigh_{s}_2001_2015.npy'))
    a = np.full((125, 100), np.nan); a[iy[bd], ix[bd]] = pv
    ax = axs[0, j]; ax.set_facecolor('white')
    im = ax.imshow(a, extent=extent, cmap=p_cmap, norm=p_norm, interpolation='nearest')
    outline(ax)
    ax.set_title(f'{NAMES[s]}: P(classed Very High)'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
    cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=[0.05, 0.175, 0.375, 0.625, 0.875]); cb.ax.set_yticklabels(p_labels)
    a = band(s, '2001_2025', 4); ax = axs[1, j]; im = ax.imshow(a, extent=extent, cmap=cls_cmap, norm=cls_norm)
    outline(ax)
    ax.set_title(f'{NAMES[s]}: class, 2001–2025'); ax.set_xlim(88, 93); ax.set_ylim(20.5, 26.75)
    cb = plt.colorbar(im, ax=ax, shrink=0.6, ticks=range(1, 6)); cb.ax.set_yticklabels(labels)
plt.tight_layout(); plt.savefig(os.path.join(FIG, 'fig13_robustness_2025.png'), dpi=100); plt.close()
print('figures written to', FIG)
