"""Step 17 - Monthly BMD soil moisture table in the same layout as the NASA POWER table (SMDI_with_cellid.csv).

One row per station and month, a complete month sequence from January of the station's first year to its last
observed month (months without readings have empty values and n_obs = 0).
Columns: station_id, station, lat, lon, year, month, season, season_year, n_obs,
         sm_05cm ... sm_50cm (monthly mean, % of dry weight), sm_mean_5depths, sm_0_50cm (depth-weighted 0-50 cm)
Season as in the thesis: pre = Mar-May, mon = Jun-Sep, post = Oct-Feb (Jan-Feb belong to the previous season-year).
NOTE: lat/lon are APPROXIMATE town locations (the BMD files contain no coordinates); replace them with the
official BMD station coordinates when available.
Input: soil_moisture_organized/bmd_soil_moisture_monthly.csv (step 16)
Output: BMD_soil_moisture_monthly_with_stationid.csv (project folder)
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = pd.read_csv(os.path.join(ROOT, 'soil_moisture_organized', 'bmd_soil_moisture_monthly.csv'))
st = pd.read_csv(os.path.join(ROOT, 'soil_moisture_organized', 'bmd_stations.csv'))
SM = ['sm_05cm', 'sm_10cm', 'sm_20cm', 'sm_30cm', 'sm_50cm', 'sm_mean_5depths', 'sm_0_50cm']

rows = []
for s in st.itertuples():
    d = m[m.station == s.station]
    first_year = d.year.min()
    last = d.sort_values(['year', 'month']).iloc[-1]            # last month with readings
    months = pd.period_range(f'{first_year}-01', f'{int(last.year)}-{int(last.month):02d}', freq='M')
    grid = pd.DataFrame({'year': months.year, 'month': months.month})
    grid = grid.merge(d[['year', 'month', 'n_obs'] + SM], on=['year', 'month'], how='left')
    grid.insert(0, 'lon', s.lon_approx); grid.insert(0, 'lat', s.lat_approx)
    grid.insert(0, 'station', s.station); grid.insert(0, 'station_id', s.station_id)
    rows.append(grid)
out = pd.concat(rows, ignore_index=True)
out['n_obs'] = out.n_obs.fillna(0).astype(int)
out['season'] = out.month.map({1: 'post', 2: 'post', 3: 'pre', 4: 'pre', 5: 'pre', 6: 'mon', 7: 'mon', 8: 'mon', 9: 'mon',
                               10: 'post', 11: 'post', 12: 'post'})
out['season_year'] = np.where(out.month <= 2, out.year - 1, out.year)
out[SM] = out[SM].round(3)
out = out[['station_id', 'station', 'lat', 'lon', 'year', 'month', 'season', 'season_year', 'n_obs'] + SM]
out = out.sort_values(['station_id', 'year', 'month'])
dst = os.path.join(ROOT, 'BMD_soil_moisture_monthly_with_stationid.csv')
out.to_csv(dst, index=False)
print(out.shape, '->', dst)
print('months with data:', (out.n_obs > 0).sum(), '| empty months:', (out.n_obs == 0).sum())
print(out.groupby(['station_id', 'station']).agg(first=('year', 'min'), last=('year', 'max'), months=('month', 'size'),
                                                 with_data=('n_obs', lambda x: int((x > 0).sum()))).to_string())
print(out.head(4).to_string())
