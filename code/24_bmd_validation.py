"""Validation of the downscaled SMDI with BMD station soil moisture (remaining work of Section 5.9).

Steps
1. Station SMDI: monthly BMD soil moisture (0-50 cm, % volume) -> SMDI with the formula of Narasimhan & Srinivasan (2005),
   baseline 2003-2015 per station and calendar month (same definition as the NASA POWER SMDI, Section 4.5.1).
2. Seasonal means (pre-monsoon Mar-May, monsoon Jun-Sep, post-monsoon Oct-Feb), at least 2 months with data.
3. Compare with the quantile-corrected downscaled SMDI of the 0.05 deg pixel that contains the station and with the
   NASA POWER SMDI of the nearest cell:
   - 2003-2015 (training period): Spearman rho of season-year values pooled over stations, and per station;
   - 2016-2025: the downscaled SMDI is computed from CHIRPS only, so these years are an out-of-sample test of the
     model (the NASA POWER series is not used after 2015);
   - drought detection: share of station drought seasons (SMDI <= -1) that are also drought-ish in the model (SMDI < 0).
4. The post-2015 shift: mean station soil moisture in 2016-2025 minus 2003-2015, in station standard deviations,
   compared with the same statistic for NASA POWER root-zone wetness at the nearest cell.
Outputs: outputs_v3/validation/bmd_validation.csv, bmd_shift.csv, bmd_pairs.csv, figures/fig_bmd_validation.png
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r'D:\Thesis\drought_features'
V = os.path.join(ROOT, 'outputs_v3', 'validation'); FIG = os.path.join(ROOT, 'outputs_v3', 'figures')
SEASON = {3: 'pre', 4: 'pre', 5: 'pre', 6: 'mon', 7: 'mon', 8: 'mon', 9: 'mon',
          10: 'post', 11: 'post', 12: 'post', 1: 'post', 2: 'post'}

# ---------- 1. station SMDI ----------
m = pd.read_csv(os.path.join(ROOT, 'soil_moisture_organized', 'bmd_soil_moisture_monthly.csv'))
st = pd.read_csv(os.path.join(ROOT, 'soil_moisture_organized', 'bmd_stations.csv'))
m = m.dropna(subset=['sm_0_50cm'])
m['t'] = m.year * 12 + m.month - 1


def smdi_station(g):
    """SMDI of one station; the recursion restarts after a gap of one month or more."""
    g = g.sort_values('t').copy()
    base = g[(g.year >= 2003) & (g.year <= 2015)]
    clim = base.groupby('month').sm_0_50cm.agg(['median', 'min', 'max', 'count'])
    g = g.join(clim, on='month')
    ok = g['count'] >= 5                                   # at least 5 baseline years for that calendar month
    sm, md, mn, mx = g.sm_0_50cm, g['median'], g['min'], g['max']
    sd = np.where(sm <= md, (sm - md) / (md - mn).replace(0, np.nan), (sm - md) / (mx - md).replace(0, np.nan)) * 100
    out, prev, prev_t = [], None, None
    for t, s, o in zip(g.t, sd, ok):
        if not o or np.isnan(s):
            out.append(np.nan); prev = None; continue
        v = s / 50 if (prev is None or t - prev_t != 1) else 0.5 * prev + s / 50
        out.append(v); prev, prev_t = v, t
    g['smdi'] = out
    return g


m = pd.concat([smdi_station(g) for _, g in m.groupby('station')])
m['season'] = m.month.map(SEASON)
m['season_year'] = np.where(m.month <= 2, m.year - 1, m.year)
seas = (m.dropna(subset=['smdi']).groupby(['station', 'season', 'season_year'])
        .agg(st_smdi=('smdi', 'mean'), n=('smdi', 'size'), sm=('sm_0_50cm', 'mean')).reset_index())
seas = seas[seas.n >= 2]

# ---------- 2. model and NASA POWER values ----------
z = np.load(os.path.join(ROOT, 'outputs_v3', 'improved', 'seasonal_smdi_corrected.npz'))
iy, ix = z['iy'], z['ix']
cells = pd.read_csv(os.path.join(ROOT, 'outputs_v3', 'cell_table.csv'),
                    usecols=['cell_id', 'lat', 'lon', 'year', 'month', 'season', 'smdi', 'gwetroot', 'season_year'])
cell_seas = cells.groupby(['cell_id', 'season', 'season_year']).smdi.mean()
cxy = cells.groupby('cell_id')[['lat', 'lon']].first()
raw = pd.read_csv(os.path.join(ROOT, 'SMDI_with_cellid.csv'))      # GWETROOT 2001-2025

rows = []
for _, s in st.iterrows():
    r, c = int((26.75 - s.lat_approx) / 0.05), int((s.lon_approx - 88.0) / 0.05)
    k = np.where((iy == r) & (ix == c))[0]
    if len(k) == 0:
        continue
    k = k[0]
    cid = ((cxy.lat - s.lat_approx) ** 2 + (cxy.lon - s.lon_approx) ** 2).idxmin()
    for _, q in seas[seas.station == s.station].iterrows():
        yrs = z[q.season + '_years']; j = np.where(yrs == q.season_year)[0]
        model = float(z[q.season + '_smdi'][j[0], k]) if len(j) else np.nan
        power = cell_seas.get((cid, q.season, q.season_year), np.nan)
        rows.append(dict(station=s.station, cell_id=cid, season=q.season, season_year=q.season_year,
                         st_smdi=q.st_smdi, model=model, power=power))
P = pd.DataFrame(rows)
P = P[(P.season_year >= 2003) & (P.season_year <= 2024)]
P.to_csv(os.path.join(V, 'bmd_pairs.csv'), index=False)


def stats(d, a, b):
    d = d.dropna(subset=[a, b])
    if len(d) < 8:
        return np.nan, np.nan, len(d), np.nan
    rho, p = spearmanr(d[a], d[b])
    dr = d[d[a] <= -1.0]
    hit = (dr[b] < 0).mean() if len(dr) else np.nan
    return rho, p, len(d), hit


res = []
for per, (y0, y1) in {'2003-2015': (2003, 2015), '2016-2024': (2016, 2024)}.items():
    for sea in ['pre', 'mon', 'post', 'all']:
        d = P[(P.season_year >= y0) & (P.season_year <= y1)]
        if sea != 'all':
            d = d[d.season == sea]
        r1, p1, n1, h1 = stats(d, 'st_smdi', 'model')
        r2, p2, n2, h2 = stats(d, 'st_smdi', 'power') if per == '2003-2015' else (np.nan,) * 4
        # median of per-station Spearman (stations with >= 8 season-years)
        per_st = [spearmanr(g.st_smdi, g.model)[0] for _, g in d.dropna(subset=['model']).groupby('station') if len(g) >= 8]
        res.append(dict(period=per, season=sea, n=n1, rho_model=r1, p_model=p1, hit_model=h1,
                        rho_power=r2, p_power=p2, hit_power=h2,
                        median_station_rho=np.median(per_st) if per_st else np.nan, n_stations=len(per_st)))
R = pd.DataFrame(res)
R.to_csv(os.path.join(V, 'bmd_validation.csv'), index=False)
print(R.round(3).to_string())

# ---------- 4. post-2015 shift: BMD vs NASA POWER ----------
sh = []
for _, s in st.iterrows():
    g = m[m.station == s.station]
    a, b = g[(g.year >= 2003) & (g.year <= 2015)].sm_0_50cm, g[(g.year >= 2016)].sm_0_50cm
    if len(a) < 60 or len(b) < 40:
        continue
    cid = ((cxy.lat - s.lat_approx) ** 2 + (cxy.lon - s.lon_approx) ** 2).idxmin()
    gw = raw[raw.cell_id == cid]
    ga, gb = gw[gw.year <= 2015].gwetroot, gw[gw.year >= 2016].gwetroot
    # remove the seasonal cycle before taking the standard deviation
    an = g.sm_0_50cm - g.groupby('month').sm_0_50cm.transform('mean')
    gan = gw.gwetroot - gw.groupby('month').gwetroot.transform('mean')
    sh.append(dict(station=s.station, bmd_2003_15=a.mean(), bmd_2016_25=b.mean(),
                   bmd_shift_sd=(b.mean() - a.mean()) / an.std(),
                   power_shift_sd=(gb.mean() - ga.mean()) / gan.std()))
S = pd.DataFrame(sh)
S.to_csv(os.path.join(V, 'bmd_shift.csv'), index=False)
print(S.round(2).to_string())
print('median shift BMD %.2f SD, NASA POWER %.2f SD' % (S.bmd_shift_sd.median(), S.power_shift_sd.median()))

# ---------- figure ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 5.0))
d = P[(P.season_year <= 2015)].dropna(subset=['model'])
cols = {'pre': '#c8553d', 'mon': '#2a7f8f', 'post': '#d9a035'}
names = {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}
for sea, c in cols.items():
    q = d[d.season == sea]
    ax[0].scatter(q.st_smdi, q.model, s=14, color=c, alpha=.75, label=names[sea], edgecolor='none')
ax[0].axhline(0, color='0.7', lw=.6); ax[0].axvline(0, color='0.7', lw=.6)
r = R[(R.period == '2003-2015') & (R.season == 'all')].iloc[0]
ax[0].set_title(f'a) 2003–2015: Spearman ρ = {r.rho_model:.2f} (n = {int(r.n)})', fontsize=10, loc='left')
ax[0].set_xlabel('BMD station SMDI (seasonal mean)'); ax[0].set_ylabel('Downscaled SMDI at the station pixel')
ax[0].legend(frameon=False, fontsize=8, loc='upper left')
S2 = S.sort_values('bmd_shift_sd')
y = np.arange(len(S2))
ax[1].barh(y - .2, S2.power_shift_sd, height=.38, color='#7a6a5d', label='NASA POWER root-zone wetness')
ax[1].barh(y + .2, S2.bmd_shift_sd, height=.38, color='#2a7f8f', label='BMD station soil moisture')
ax[1].set_yticks(y); ax[1].set_yticklabels(S2.station, fontsize=8); ax[1].axvline(0, color='k', lw=.6)
ax[1].set_xlabel('Change of the mean, 2016–2025 vs 2003–2015 (SD)')
ax[1].set_title('b) Shift after 2015', fontsize=10, loc='left')
ax[1].legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=1)
for a in ax:
    for sp in ['top', 'right']:
        a.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig_bmd_validation.png'), dpi=300, bbox_inches='tight', pad_inches=0.05)
print('saved')
