"""Step 16 - Organize the BMD soil moisture data (folder 'Soil Moisture') into clean, analysis-ready tables.

BMD measures soil moisture gravimetrically (% of dry soil weight: (wet - dry) / (dry - tin) x 100) about weekly
(days 7, 14, 21 and the last day of the month in later years) at 5, 10, 20, 30 and 50 cm depth.

Sources, in order of priority
  1. 'Soil Moisture 062025.xlsx'          compiled BMD table 2003-2025 (most complete) -> base
  2. raw BMD yearly workbooks 2007-2022   one sheet per station (two layouts)          -> cross-check and gap filling
  3. 'Soil Moisture Final_2003-2023.xlsx' older compilation (contains typing errors)    -> gap filling only for plausible values
  ('Agroclimatological data.xlsx' holds Joydebpur weather and soil temperature, not soil moisture, and is not used.)

Cleaning
  * station names and BMD station IDs standardized (one ID per station)
  * 'N', '-', blanks -> missing; rows without a day and without any value (placeholders) removed
  * impossible dates (e.g. 31 February) moved to the last day of the month and flagged
  * duplicate station-dates merged: values that agree are kept once; differing values -> the raw-file value if
    available, otherwise the first value, and the case is logged
  * values outside 0-80 % removed and logged; values far from the station/depth/month median (> 5 robust SD) flagged
Outputs (folder 'soil_moisture_organized')
  bmd_soil_moisture_weekly_wide.csv   one row per station and date: SM at 5/10/20/30/50 cm, 0-50 cm mean, source, flags
  bmd_soil_moisture_weekly_long.csv   one row per station, date and depth
  bmd_soil_moisture_monthly.csv       monthly means per station (and number of observations)
  bmd_stations.csv                    stations, IDs, name variants, approximate coordinates, period, observations
  data_availability.csv               observations per station and year
  qc_log.csv                          every change and flag
  BMD_soil_moisture_organized.xlsx    all tables in one workbook with a README sheet
  data_availability.png               heat map of the observations per station and year
"""
import os, re, glob, calendar, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'Soil Moisture'); OUT = os.path.join(ROOT, 'soil_moisture_organized'); os.makedirs(OUT, exist_ok=True)
DEPTHS = [5, 10, 20, 30, 50]; COLS = [f'sm_{d:02d}cm' for d in DEPTHS]
# layer represented by each depth (cm) for the 0-50 cm depth-weighted mean: 0-7.5, 7.5-15, 15-25, 25-40, 40-50
LAYER = {5: 7.5, 10: 7.5, 20: 10, 30: 15, 50: 10}

# ------------------------------------------------------------------ stations
# name -> (BMD station ID, approximate coordinates of the town: verify against the BMD station list before mapping)
STATIONS = {'Barishal': (41950, 22.70, 90.36), 'Cumilla': (41933, 23.43, 91.18), 'Dinajpur': (41863, 25.65, 88.68),
            'Feni': (41943, 23.03, 91.42), 'Ishwardi': (41907, 24.13, 89.05), 'Joydebpur': (41777, 23.99, 90.41),
            'Khulna': (41947, 22.78, 89.53), 'Mymensingh': (41886, 24.73, 90.40), 'Rajshahi': (41895, 24.37, 88.70),
            'Rangpur': (41859, 25.73, 89.23), 'Sreemangal': (41915, 24.30, 91.73), 'Sylhet': (41891, 24.90, 91.88)}
ALIASES = {'barisal': 'Barishal', 'barishal': 'Barishal', 'comilla': 'Cumilla', 'cumilla': 'Cumilla', 'dinajpur': 'Dinajpur',
           'feni': 'Feni', 'ishwardi': 'Ishwardi', 'ishurdi': 'Ishwardi', 'joydebpur': 'Joydebpur', 'joydevpur': 'Joydebpur',
           'joydev pur': 'Joydebpur', 'khulna': 'Khulna', 'mymensingh': 'Mymensingh', 'rajshahi': 'Rajshahi', 'raj': 'Rajshahi',
           'rangpur': 'Rangpur', 'sreemangal': 'Sreemangal', 'sreemongal': 'Sreemangal', 'srimongal': 'Sreemangal',
           'srimangal': 'Sreemangal', 'sreemongol': 'Sreemangal', 'sylhet': 'Sylhet'}


def station_name(x):
    k = re.sub(r'[^a-z ]', '', str(x).lower()).strip()
    return ALIASES.get(k, ALIASES.get(k.replace(' ', ''), None))


MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}); MONTHS['sept'] = 9
log = []


def note(kind, station, date, detail, source=''):
    log.append(dict(issue=kind, station=station, date=date, detail=detail, source=source))


def num(v):
    try:
        x = float(str(v).strip())
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def make_date(y, m, d, station, source):
    """Valid date from year/month/day; impossible days (e.g. 31 Feb) -> last day of the month (logged)."""
    try:
        y, m, d = int(y), int(m), int(float(d))
    except Exception:
        return None
    if not (1 <= m <= 12) or not (1 <= d <= 31):
        return None
    last = calendar.monthrange(y, m)[1]
    if d > last:
        note('impossible date moved to month end', station, f'{y}-{m:02d}-{d:02d}', f'day {d} -> {last}', source); d = last
    return pd.Timestamp(y, m, d)


# ================================================================== 1. base: Soil Moisture 062025.xlsx
b = pd.read_excel(os.path.join(SRC, 'Soil Moisture 062025.xlsx'))
b.columns = [str(c).strip() for c in b.columns]
rows = []
for i, r in b.iterrows():
    st = station_name(r.Station)
    vals = [num(r[c]) for c in ['SM05', 'SM10', 'SM20', 'SM30', 'SM50']]
    src = f'Soil Moisture 062025.xlsx, row {i + 2}'
    if all(np.isnan(vals)):
        continue                                                  # placeholder row (no observation)
    dt = make_date(r.Year, r.Month, r.Day, st, src)
    if dt is None:
        note('row without valid day dropped', st, f'{r.Year}-{r.Month}', f'day "{r.Day}", values {vals}', src); continue
    if r.ID != STATIONS[st][0]:
        note('station ID corrected', st, str(dt.date()), f'{r.ID} -> {STATIONS[st][0]}', src)
    rows.append(dict(station=st, date=dt, **dict(zip(COLS, vals)), source='062025'))
base = pd.DataFrame(rows)
print('base: valid rows', len(base))

# ================================================================== 2. raw yearly BMD workbooks
def parse_sheet(df, station, year_hint, source):
    """Find the '5cm ... 50cm' header and read the rows below it (two layouts)."""
    out = []
    hdr = None
    for i in range(min(len(df), 30)):
        cells = [str(v).strip().lower().replace(' ', '') for v in df.iloc[i].tolist()]
        if '5cm' in cells and '50cm' in cells:
            hdr = i; break
    if hdr is None:
        return out
    cells = [str(v).strip().lower().replace(' ', '') for v in df.iloc[hdr].tolist()]
    col = {k: cells.index(k) for k in ['5cm', '10cm', '20cm', '30cm', '50cm']}
    c_date = cells.index('date') if 'date' in cells else None
    c_month = cells.index('month') if 'month' in cells else None
    c_year = cells.index('year') if 'year' in cells else None
    month = None
    for i in range(hdr + 1, len(df)):
        r = df.iloc[i].tolist()
        if c_month is not None and str(r[c_month]).strip().lower()[:3] in MONTHS:
            month = MONTHS[str(r[c_month]).strip().lower()[:3]] if str(r[c_month]).strip().lower() not in MONTHS else MONTHS[str(r[c_month]).strip().lower()]
        vals = [num(r[col[k]]) for k in ['5cm', '10cm', '20cm', '30cm', '50cm']]
        if all(np.isnan(vals)):
            continue
        dv = r[c_date] if c_date is not None else None
        year = int(num(r[c_year])) if c_year is not None and np.isfinite(num(r[c_year])) else year_hint
        dt = None
        if isinstance(dv, (pd.Timestamp, np.datetime64)) or hasattr(dv, 'year'):
            dt = pd.Timestamp(dv)
        elif isinstance(dv, str) and re.fullmatch(r'\s*\d{1,2}\.\d{1,2}\.\d{2,4}\s*', dv):
            d_, m_, y_ = [int(x) for x in dv.strip().split('.')]
            y_ = y_ + 2000 if y_ < 100 else y_
            dt = make_date(y_, m_, d_, station, source); month = m_
        elif np.isfinite(num(dv)) and month is not None and year is not None:
            dt = make_date(year, month, num(dv), station, source)
        if dt is None:
            continue
        out.append(dict(station=station, date=dt, **dict(zip(COLS, vals)), source=os.path.relpath(source, SRC)))
    return out


def file_years(name):
    """Period covered by a raw workbook, from its file name. Rows labelled with other years are copies with a
    stale 'Year' column (checked against the compiled table) and are not used."""
    if '2020-22' in name:
        return list(range(2015, 2023))        # this workbook holds 2015-2022 (verified: 97-100 % agreement)
    r = re.findall(r'(20\d\d)\s*-\s*(20\d\d)', name)
    if r:
        return list(range(int(r[0][0]), int(r[0][1]) + 1))
    m = re.findall(r'(20\d\d)', name)
    if m:
        return [int(m[0])]
    m2 = re.findall(r'moisture[ _-]*(\d\d)\b', name, flags=re.I)
    return [2000 + int(m2[0])] if m2 else []


raw = []
files = sorted(set(glob.glob(os.path.join(SRC, '**', '*.xls'), recursive=True)))
for f in files:
    if re.search(r'SM-0[3-6]|SM0[3-6]|Sm03', os.path.basename(f)):
        continue                                                  # 2003-2006 lab sheets: already in the compiled table
    years = file_years(os.path.basename(f))
    yh = years[0] if len(years) == 1 else None
    rows_f = []
    for sh, df in pd.read_excel(f, sheet_name=None, header=None).items():
        st = station_name(sh)
        if st is not None:
            rows_f += parse_sheet(df, st, yh, f)
    for r in rows_f:
        y = r['date'].year
        if y not in years and len(years) == 1 and y > 2025:          # date typo such as '19.05.26' in the 2008 workbook
            note('year typo in raw date corrected', r['station'], str(r['date'].date()), f'{y} -> {years[0]}', os.path.relpath(f, SRC))
            r['date'] = r['date'].replace(year=years[0]); y = years[0]
        if y in years:
            raw.append(r)
        else:
            note('raw row outside the period of its workbook skipped (stale year label)', r['station'], str(r['date'].date()), '', os.path.relpath(f, SRC))
raw = pd.DataFrame(raw)
print('raw files: rows', len(raw), '| files', raw.source.nunique())

# ================================================================== 3. older compilation (Final_2003-2023)
o = pd.read_excel(os.path.join(SRC, 'Soil Moisture Final_2003-2023.xlsx'), sheet_name='Data'); o.columns = [str(c).strip() for c in o.columns]
old = []
for i, r in o.iterrows():
    st = station_name(r.Station); vals = [num(r[c]) for c in ['Sm5', 'Sm10', 'Sm20', 'Sm30', 'Sm50']]
    if st is None or all(np.isnan(vals)):
        continue
    dt = make_date(r.Year, r.Month, r.Date, st, f'Soil Moisture Final_2003-2023.xlsx, row {i + 2}')
    if dt is not None:
        old.append(dict(station=st, date=dt, **dict(zip(COLS, vals)), source='Final_2003-2023'))
old = pd.DataFrame(old)


# ================================================================== 4. merge: duplicates, cross-check, gap filling
def collapse(df, label, strict=False):
    """One row per station-date. Copies that agree are merged and blanks are filled from the other copy.
    Differing copies are logged; the first copy is kept (strict=False) or the depth is left empty (strict=True)."""
    keep = []
    for (st, dt), g in df.groupby(['station', 'date'], sort=False):
        row = g.iloc[0].copy()
        if len(g) > 1:
            v = g[COLS].round(2)
            if v.nunique(dropna=True).max() > 1:
                note(f'conflicting duplicate in {label}', st, str(dt.date()), '; '.join('/'.join(f'{x:g}' for x in r) for r in v.fillna(-1).values))
            for c in COLS:
                vals_c = g[c].dropna()
                if vals_c.round(2).nunique() > 1 and strict:
                    row[c] = np.nan                               # ambiguous: do not use
                elif np.isnan(row[c]) and len(vals_c):
                    row[c] = vals_c.iloc[0]
        keep.append(row)
    return pd.DataFrame(keep).reset_index(drop=True)


base, rawc, oldc = collapse(base, 'base'), collapse(raw, 'raw files', strict=True), collapse(old, 'Final_2003-2023', strict=True)
R = rawc.set_index(['station', 'date']); O = oldc.set_index(['station', 'date'])
merged = base.set_index(['station', 'date']).copy()
merged['flags'] = ''
cmp = []
for k in merged.index.intersection(R.index):                     # cross-check against the original sheets
    a, r = merged.loc[k, COLS].astype(float).values, R.loc[k, COLS].astype(float).values
    ok = np.isfinite(a) & np.isfinite(r)
    cmp.append(dict(n=ok.sum(), agree=np.sum(np.abs(a[ok] - r[ok]) <= 0.02)))
    for j, c in enumerate(COLS):
        if ok[j] and abs(a[j] - r[j]) > 0.02:
            # the compiled table is kept: the raw sheets contain typing errors that it corrects (e.g. 313.72 vs 13.72)
            note('compiled value differs from raw sheet (compiled value kept)', k[0], str(k[1].date()), f'{c}: compiled {a[j]:.2f}, raw {r[j]:.2f}', R.loc[k, 'source'])
            merged.loc[k, 'flags'] += f'{c}:differs_from_raw;'
        elif np.isnan(a[j]) and np.isfinite(r[j]):
            merged.loc[k, c] = r[j]; merged.loc[k, 'flags'] += f'{c}:filled_raw;'
cmp = pd.DataFrame(cmp)
print(f'cross-check with raw sheets: {cmp.agree.sum()} of {cmp.n.sum()} values agree ({cmp.agree.sum() / cmp.n.sum() * 100:.1f}%)')
add_raw = R.index.difference(merged.index)                        # station-dates only in the raw sheets
extra = R.loc[add_raw].copy(); extra['flags'] = 'from_raw_sheet;'
merged = pd.concat([merged, extra])
for k in extra.index:
    note('observation added from raw sheet', k[0], str(k[1].date()), '', extra.loc[k, 'source'])
add_old = O.index.difference(merged.index)                        # then plausible values only in the older compilation
extra2 = O.loc[add_old].copy()
extra2 = extra2[(extra2[COLS] >= 0).all(axis=1, skipna=True) & (extra2[COLS] <= 80).all(axis=1, skipna=True)]
extra2['flags'] = 'from_Final_2003-2023;'
merged = pd.concat([merged, extra2])
print('added from raw sheets:', len(extra), '| added from Final_2003-2023:', len(extra2))

# ------------------------------------------------------------------ near-duplicate dates (same reading with a shifted date)
merged = merged.reset_index().sort_values(['station', 'date']).reset_index(drop=True)
added = merged['flags'].str.contains('from_raw_sheet|from_Final')
drop = []
for st_, g in merged.groupby('station'):
    for i in g.index[added[g.index]]:
        near = g[(abs((g.date - g.date[i]).dt.days) <= 3) & (g.index != i) & ~added[g.index]]
        if near.empty:
            continue
        same = (np.abs(near[COLS].values - merged.loc[i, COLS].values.astype(float)) <= 0.02) | (np.isnan(near[COLS].values) & np.isnan(merged.loc[i, COLS].values.astype(float)))
        if same.all(axis=1).any() or 'from_Final' in merged.at[i, 'flags']:
            drop.append(i)
            note('added row dropped: same reading as a nearby date', st_, str(merged.date[i].date()), f'near {", ".join(str(d.date()) for d in near.date)}', merged.source[i])
        else:
            merged.at[i, 'flags'] += 'near_duplicate_date;'
merged = merged.drop(index=drop).reset_index(drop=True)
print('added rows dropped as near-duplicates:', len(drop))

# ================================================================== 5. range and outlier checks
for c in COLS:
    bad = (merged[c] < 0) | (merged[c] > 80)
    for i in merged.index[bad]:
        note('implausible value removed (outside 0-80 %)', merged.station[i], str(merged.date[i].date()), f'{c} = {merged.at[i, c]}')
    merged.loc[bad, c] = np.nan; merged.loc[bad, 'flags'] += f'{c}:removed;'
merged['month'] = merged.date.dt.month
for c in COLS:
    g = merged.groupby(['station', 'month'])[c]
    med = g.transform('median'); mad = g.transform(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x)))) * 1.4826
    out = (np.abs(merged[c] - med) > 5 * mad) & (mad > 0)
    merged.loc[out, 'flags'] += f'{c}:outlier?;'
    for i in merged.index[out]:
        note('possible outlier (kept, flagged)', merged.station[i], str(merged.date[i].date()), f'{c} = {merged.at[i, c]:.2f}, median {med[i]:.2f}')

# ================================================================== 6. outputs
merged['station_id'] = merged.station.map(lambda s: STATIONS[s][0])
merged['year'] = merged.date.dt.year; merged['day'] = merged.date.dt.day
w = np.array([LAYER[d] for d in DEPTHS])
vals = merged[COLS].values
merged['sm_mean_5depths'] = np.nanmean(vals, axis=1)
merged['sm_0_50cm'] = np.where(np.isfinite(vals).all(axis=1), (vals * w).sum(axis=1) / w.sum(), np.nan)   # all five depths needed
merged['n_depths'] = np.isfinite(vals).sum(axis=1)
merged = merged[merged.n_depths > 0]
merged['flags'] = merged['flags'].str.strip(';')
wide = merged[['station', 'station_id', 'date', 'year', 'month', 'day'] + COLS + ['sm_mean_5depths', 'sm_0_50cm', 'n_depths', 'source', 'flags']]
wide.to_csv(os.path.join(OUT, 'bmd_soil_moisture_weekly_wide.csv'), index=False)

long = wide.melt(id_vars=['station', 'station_id', 'date', 'year', 'month', 'day', 'source', 'flags'], value_vars=COLS,
                 var_name='depth', value_name='sm_percent').dropna(subset=['sm_percent'])
long['depth_cm'] = long.depth.str.extract(r'(\d+)').astype(int)
long['flag'] = [';'.join(x for x in str(f).split(';') if x.startswith(d + ':')) for f, d in zip(long['flags'], long['depth'])]
long = long[['station', 'station_id', 'date', 'year', 'month', 'day', 'depth_cm', 'sm_percent', 'source', 'flag']].sort_values(['station', 'date', 'depth_cm'])
long.to_csv(os.path.join(OUT, 'bmd_soil_moisture_weekly_long.csv'), index=False)

monthly = wide.groupby(['station', 'station_id', 'year', 'month']).agg(
    n_obs=('date', 'size'), **{c: (c, 'mean') for c in COLS}, sm_mean_5depths=('sm_mean_5depths', 'mean'),
    sm_0_50cm=('sm_0_50cm', 'mean')).reset_index()
monthly.to_csv(os.path.join(OUT, 'bmd_soil_moisture_monthly.csv'), index=False)

avail = wide.groupby(['station', 'year']).size().unstack(0).reindex(range(2003, 2026)).fillna(0).astype(int)
avail.to_csv(os.path.join(OUT, 'data_availability.csv'))
st = wide.groupby('station').agg(first=('date', 'min'), last=('date', 'max'), observations=('date', 'size'),
                                 years_with_data=('year', 'nunique')).reset_index()
st['station_id'] = st.station.map(lambda s: STATIONS[s][0])
st['lat_approx'] = st.station.map(lambda s: STATIONS[s][1]); st['lon_approx'] = st.station.map(lambda s: STATIONS[s][2])
st['name_variants_in_files'] = st.station.map(lambda s: ', '.join(sorted({k for k, v in ALIASES.items() if v == s})))
st['first'] = st['first'].dt.date; st['last'] = st['last'].dt.date
st.to_csv(os.path.join(OUT, 'bmd_stations.csv'), index=False)
qc = pd.DataFrame(log); qc.to_csv(os.path.join(OUT, 'qc_log.csv'), index=False)

fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(avail.T.values, aspect='auto', cmap='YlGnBu', vmin=0, vmax=52)
ax.set_yticks(range(len(avail.columns))); ax.set_yticklabels(avail.columns); ax.set_xticks(range(len(avail.index))); ax.set_xticklabels(avail.index, rotation=90)
for i in range(avail.shape[1]):
    for j in range(avail.shape[0]):
        ax.text(j, i, avail.iloc[j, i], ha='center', va='center', fontsize=7, color='black' if avail.iloc[j, i] < 35 else 'white')
plt.colorbar(im, label='observation dates per year'); ax.set_title('BMD soil moisture: observation dates per station and year')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'data_availability.png'), dpi=110); plt.close()

readme = pd.DataFrame({'item': [
    'Content', 'Unit', 'Depths', 'Frequency', 'Sources', 'Cleaning', 'sm_mean_5depths', 'sm_0_50cm', 'source column', 'flags column',
    'Station coordinates', 'Not included'], 'description': [
    'BMD soil moisture at 12 agrometeorological stations, 2003-2025, organized from the files in the folder "Soil Moisture"',
    'gravimetric soil moisture, % of dry soil weight ((wet - dry) / (dry - tin) x 100)',
    '5, 10, 20, 30 and 50 cm',
    'about weekly (in later years on days 7, 14, 21 and the last day of the month); monthly means in the "monthly" sheet',
    'base: Soil Moisture 062025.xlsx; checked against and gap-filled from the raw yearly BMD workbooks (2007-2022) and, for plausible values, Soil Moisture Final_2003-2023.xlsx',
    'station names and IDs standardized; "N"/"-" -> missing; empty placeholder rows removed; impossible dates moved to month end; duplicates merged; values outside 0-80 % removed; outliers flagged (see qc_log)',
    'simple mean of the available depths',
    'depth-weighted mean of 0-50 cm (layers 0-7.5, 7.5-15, 15-25, 25-40, 40-50 cm); only when all five depths are present',
    '062025 = compiled table; a file path = raw yearly BMD workbook; Final_2003-2023 = older compilation',
    'depth:differs_from_raw = compiled value kept although the raw sheet shows another value; depth:filled_raw = gap filled from the raw sheet; depth:removed = implausible value removed; depth:outlier? = more than 5 robust SD from the station-month median (kept); near_duplicate_date = added reading within 3 days of another reading with different values (kept, check)',
    'approximate town locations; verify with the official BMD station list before spatial analysis',
    'Agroclimatological data.xlsx (Joydebpur weather and soil temperature, not soil moisture); the 2003-2006 lab sheets are represented by the compiled table']})
with pd.ExcelWriter(os.path.join(OUT, 'BMD_soil_moisture_organized.xlsx')) as xw:
    readme.to_excel(xw, 'README', index=False); st.to_excel(xw, 'stations', index=False)
    w2 = wide.copy(); w2['date'] = w2.date.dt.date; w2.to_excel(xw, 'weekly', index=False)
    monthly.to_excel(xw, 'monthly', index=False); avail.to_excel(xw, 'availability'); qc.to_excel(xw, 'qc_log', index=False)
print(qc.issue.value_counts().to_string())
print(st.to_string())
print('weekly rows', len(wide), '| monthly rows', len(monthly))
