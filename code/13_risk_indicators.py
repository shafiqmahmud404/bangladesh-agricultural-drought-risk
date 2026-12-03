"""Step 13 - Exposure and vulnerability indicators for the 544 upazilas (Objective 2).

Spatial unit: BBS upazila boundaries (544 units, distributed by geoBoundaries; same units as the 2011 census).

Exposure
  E1 cropland share          ESA WorldCover 2020 (10 m, class 40 'cropland'), read at ~80 m
  E2 agricultural population  persons employed in agriculture per km2, Population and Housing Census 2011
                              (BBS; tables compiled by the U.S. Census Bureau, 2021)
  E3 rain-fed share           1 - (area equipped for irrigation / cropland area); FAO GMIA v5 (circa 2005)
  E4 livestock density        tropical livestock units per km2 (cattle, buffaloes 0.5; goats, sheep 0.1);
                              FAO Gridded Livestock of the World 4 (2015)
Vulnerability
  V1 poverty rate            % poor population, BBS upazila poverty estimates (2015/16) via INFORM Bangladesh 2022
  V2 literacy (inverted)     adult literacy rate, BBS 2021 via INFORM
  V3 safe water (inverted)   % households using tap or tube-well water, Census 2011
  V4 female-headed households % of households, BBS 2021 via INFORM
Additional columns: INFORM drought exposure (Kharif, Rabi) and INFORM drought risk (validation);
JMP basic drinking water 2019 (sensitivity).
Writes risk_data/upazila_indicators.csv and risk_data/upazila_grid_002.tif (upazila id on the 0.002 deg grid)
"""
import re, difflib, glob, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from osgeo import gdal, ogr
from common import *

RD = p('risk_data'); V = p('validation_data')
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR'); gdal.SetConfigOption('GDAL_HTTP_USERAGENT', 'Mozilla/5.0')

# ------------------------------------------------------------------ fine grid (0.002 deg) over Bangladesh
RES = 0.002; X0, X1, Y0, Y1 = 88.0, 92.75, 20.5, 26.75
NX, NY = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
GT = (X0, RES, 0, Y1, 0, -RES)
lat_c = Y1 - (np.arange(NY) + 0.5) * RES
pix_km2 = (RES * 111.32) * (RES * 111.32 * np.cos(np.radians(lat_c)))[:, None] * np.ones((1, NX))   # pixel area (km2)


def mem_grid(dtype=gdal.GDT_Int32):
    g = gdal.GetDriverByName('MEM').Create('', NX, NY, 1, dtype); g.SetGeoTransform(GT); g.SetProjection(geotransform()[1])
    return g


def rasterize_ids(path, field):
    src = ogr.Open(path); lyr = src.GetLayer(); g = mem_grid(); names = {}
    for k, f in enumerate(lyr, start=1):
        names[k] = f.GetField(field)
        tmp = ogr.GetDriverByName('MEM').CreateDataSource(''); tl = tmp.CreateLayer('t', lyr.GetSpatialRef())
        tf = ogr.Feature(tl.GetLayerDefn()); tf.SetGeometry(f.GetGeometryRef().Clone()); tl.CreateFeature(tf)
        gdal.RasterizeLayer(g, [1], tl, burn_values=[k])
    return g.ReadAsArray(), names


def warp_to_grid(src, resample='near', dtype=gdal.GDT_Float32, srcnodata=None):
    opts = dict(outputBounds=(X0, Y0, X1, Y1), xRes=RES, yRes=RES, dstSRS='EPSG:4326', resampleAlg=resample,
                outputType=dtype, format='MEM', multithread=True)
    if srcnodata is not None:
        opts['srcNodata'] = srcnodata
    return gdal.Warp('', src, **opts).ReadAsArray().astype(float)


upz, upz_names = rasterize_ids(os.path.join(V, 'geoBoundaries-BGD-ADM3_simplified.geojson'), 'shapeName')
dis, dis_names = rasterize_ids(os.path.join(V, 'geoBoundaries-BGD-ADM2_simplified.geojson'), 'shapeName')
out = gdal.GetDriverByName('GTiff').Create(os.path.join(RD, 'upazila_grid_002.tif'), NX, NY, 1, gdal.GDT_Int16, ['COMPRESS=DEFLATE'])
out.SetGeoTransform(GT); out.SetProjection(geotransform()[1]); out.GetRasterBand(1).WriteArray(upz); out = None
ids = np.arange(1, len(upz_names) + 1)
flat_id = upz.ravel()
zsum = lambda a: np.bincount(flat_id, weights=np.nan_to_num(a).ravel(), minlength=len(ids) + 1)[1:]
area = zsum(pix_km2)
print('upazilas:', len(ids), '| total area', round(area.sum()), 'km2')

# ------------------------------------------------------------------ E1 cropland (ESA WorldCover 2020)
tiles = ['N18E090', 'N21E087', 'N21E090', 'N24E087', 'N24E090']
urls = [f'/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_{t}_Map.tif' for t in tiles]
vrt = gdal.BuildVRT('/vsimem/wc.vrt', urls)
wc = gdal.Warp('', vrt, outputBounds=(X0, Y0, X1, Y1), xRes=RES, yRes=RES, resampleAlg='mode', format='MEM',
               overviewLevel='AUTO', multithread=True).ReadAsArray()
crop = (wc == 40).astype(float)
crop_km2 = zsum(crop * pix_km2)
print('cropland (WorldCover) total', round(crop_km2.sum()), 'km2')

# ------------------------------------------------------------------ E3 irrigation (GMIA v5, % of cell area equipped for irrigation)
asc = glob.glob(os.path.join(RD, 'gmia', '*.asc'))[0]
aei = warp_to_grid(gdal.Translate('', asc, format='MEM', outputSRS='EPSG:4326'), srcnodata=-9)
irr_km2 = zsum(np.clip(aei, 0, 100) / 100 * pix_km2)

# ------------------------------------------------------------------ E4 livestock (GLW4 2015, heads per pixel -> density)
akm = gdal.Open(os.path.join(RD, 'glw4', 'areakm.tif'))
tlu_density = 0
for sp, w in [('cattle', 0.5), ('buffaloes', 0.5), ('goats', 0.1), ('sheep', 0.1)]:
    da = gdal.Open(os.path.join(RD, 'glw4', f'{sp}_2015_Da.tif'))
    dens = gdal.GetDriverByName('MEM').CreateCopy('', da)
    a = da.GetRasterBand(1).ReadAsArray().astype(float); km = akm.GetRasterBand(1).ReadAsArray().astype(float)
    nd = da.GetRasterBand(1).GetNoDataValue()
    a[(a < 0) | (a == nd)] = 0
    dens.GetRasterBand(1).WriteArray(np.where(km > 0, a / km, 0))
    tlu_density = tlu_density + w * warp_to_grid(dens)
tlu_km2 = zsum(tlu_density * pix_km2)

U = pd.DataFrame({'uid': ids, 'upazila': [upz_names[k] for k in ids], 'area_km2': area,
                  'cropland_km2': crop_km2, 'irrigated_km2': irr_km2, 'tlu': tlu_km2})
U['district'] = [dis_names.get(np.bincount(dis[upz == k]).argmax(), '') if (upz == k).any() else '' for k in ids]
U['E_cropland_share'] = U.cropland_km2 / U.area_km2
U['irrigated_share'] = np.clip(U.irrigated_km2 / U.cropland_km2.replace(0, np.nan), 0, 1)
U['E_rainfed_share'] = 1 - U.irrigated_share
U['E_livestock_tlu_km2'] = U.tlu / U.area_km2


# ------------------------------------------------------------------ name matching
def norm(x):
    import unicodedata
    x = unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode()      # Ā -> A
    x = re.sub(r'\(.*?\)', ' ', x)                                                   # "Kaliganj (Gazipur)" -> "Kaliganj"
    x = x.lower().replace('sadar', '').replace('upazila', '').replace('thana', '')
    words = sorted(re.sub(r'[^a-z ]', '', x).split())                                 # "Uttar Matlab" = "Matlab Uttar"
    return ''.join(words)


ALIAS = {'jaipurhat': 'joypurhat', 'nator': 'natore', 'shariyatpur': 'shariatpur', 'jhalakati': 'jhalokathi', 'khagrachari': 'khagrachhari',
         'brahamanbaria': 'brahmanbaria', 'netrokona': 'netrakona_','chittagong': 'chattogram', 'bogra': 'bogura', 'jessore': 'jashore', 'barisal': 'barishal', 'comilla': 'cumilla',
         'nawabganj': 'chapainawabganj', 'chapainababganj': 'chapainawabganj', 'maulvibazar': 'moulvibazar', 'netrakona': 'netrakona_',
         'jhalokati': 'jhalokathi', 'kishoreganj': 'kishorganj', 'coxsbazar': 'coxsbazar'}
nd = lambda x: ALIAS.get(norm(x), norm(x))


def match_table(T, dcol, ucol, label):
    """Match rows of table T (district column dcol, upazila column ucol) to the upazilas of U."""
    T = T.copy(); T['_d'] = T[dcol].map(nd); T['_u'] = T[ucol].map(norm)
    dmap = {}
    for d in U.district.unique():
        hit = difflib.get_close_matches(nd(d), T._d.unique().tolist(), n=1, cutoff=0.75)
        dmap[d] = hit[0] if hit else None
    rows = []
    # names that differ between the boundary file and the tables (Kotwali = the Sadar upazila of Jessore;
    # Matlab Dakshin = 'Matlab' in the 2011 census; 'Tungi Para' written as one word)
    upz_alias = {('Jessore', 'Kotwali'): 'Jessore Sadar', ('Chandpur', 'Matlab Dakshin'): 'Matlab', ('Gopalganj', 'Tungi Para'): 'Tungipara'}
    for r in U.itertuples():
        cand = T[T._d == dmap.get(r.district)]
        name = upz_alias.get((r.district, r.upazila), r.upazila)
        if label.startswith('INFORM') and (r.district, r.upazila) == ('Chandpur', 'Matlab Dakshin'):
            name = r.upazila
        if label.startswith('INFORM') and (r.district, r.upazila) == ('Jessore', 'Kotwali'):
            name = r.upazila
        r = r._replace(upazila=name)
        key = norm(r.upazila) or nd(r.district)
        if norm(r.upazila) == '' and 'sadar' in r.upazila.lower():
            key = nd(r.district)
        hit = difflib.get_close_matches(key, cand._u.tolist(), n=1, cutoff=0.72)
        if not hit and 'sadar' in r.upazila.lower():
            hit = difflib.get_close_matches(nd(r.district), cand._u.tolist(), n=1, cutoff=0.6)
        rows.append(cand[cand._u == hit[0]].index[0] if hit else None)
    idx = pd.Series(rows, index=U.index)
    print(f'{label}: matched {idx.notna().sum()} of {len(U)} upazilas; unmatched:',
          U[idx.isna()].apply(lambda r: f'{r.district}/{r.upazila}', axis=1).tolist())
    dup = idx.dropna().duplicated(keep=False)
    if dup.any():
        print('   matched twice:', U[idx.isin(idx[dup.reindex(idx.index, fill_value=False)])].upazila.tolist())
    return idx


# Census 2011 (U.S. Census Bureau compilation)
xl = pd.ExcelFile(os.path.join(RD, 'bangladesh_uscb_202107.xlsx'))
eco = xl.parse('Economy').iloc[1:]; eco = eco[eco.ADM_LEVEL == 3].reset_index(drop=True)
hou = xl.parse('Housing').iloc[1:]; hou = hou[hou.ADM_LEVEL == 3].reset_index(drop=True)
i_eco = match_table(eco, 'ADM2_NAME', 'ADM3_NAME', 'census 2011 (economy)')
i_hou = match_table(hou, 'ADM2_NAME', 'ADM3_NAME', 'census 2011 (housing)')
U['agri_workers_2011'] = [float(eco.loc[i, 'OCP_AGT']) if i == i else np.nan for i in i_eco]
U['pop_2011'] = [float(eco.loc[i, 'POP_BTOTL']) if i == i else np.nan for i in i_eco]
U['E_agri_pop_density'] = U.agri_workers_2011 / U.area_km2
U['safe_water_2011'] = [100 * (float(hou.loc[i, 'UTL_WTAP']) + float(hou.loc[i, 'UTL_WTUB'])) / float(hou.loc[i, 'UTL_WTTL']) if i == i else np.nan for i in i_hou]

# INFORM Bangladesh 2022 (BBS poverty, literacy, female-headed households; JMP water; drought exposure and risk)
inf = pd.read_excel(os.path.join(RD, 'inform_bgd_2022_admin3.xlsx'), sheet_name='Indicator Data', header=1)
inf = inf[inf.iloc[:, 3].notna()].iloc[1:].reset_index(drop=True)
inf.columns = [str(c).strip() for c in inf.columns]
risk_sheet = pd.read_excel(os.path.join(RD, 'inform_bgd_2022_admin3.xlsx'), sheet_name='INFORM Upazila', header=1)
risk_sheet.columns = [str(c).strip() for c in risk_sheet.columns]
risk_sheet = risk_sheet[risk_sheet['P-Code'].astype(str).str.fullmatch(r'\d+')]
inf = inf.merge(risk_sheet[['P-Code', 'Drought Risk']], on='P-Code', how='left')
dcol = [c for c in inf.columns if c.startswith('ADMIN LEVEL-2')][0]; ucol = [c for c in inf.columns if c.startswith('ADMIN LEVEL -3')][0]
i_inf = match_table(inf, dcol, ucol, 'INFORM 2022')
take = lambda col: [pd.to_numeric(inf.loc[i, col], errors='coerce') if i == i else np.nan for i in i_inf]
U['poverty'] = take('Poor People')
U['literacy'] = take('Adult Literacy Rate')
U['female_headed'] = take('Women Headed Households')
U['water_jmp_2019'] = take('People Using at Least Basic Drinking Water Services')
U['inform_drought_kharif'] = take('Physical Exposure to Extensive Drought- Kharip (relative)')
U['inform_drought_rabi'] = take('Physical Exposure to Extensive Drought-Rabi  (relative)')
U['inform_drought_risk'] = take('Drought Risk')
U['pcode'] = [inf.loc[i, 'P-Code'] if i == i else None for i in i_inf]

U.to_csv(os.path.join(RD, 'upazila_indicators.csv'), index=False)
cols = ['E_cropland_share', 'E_agri_pop_density', 'E_rainfed_share', 'E_livestock_tlu_km2', 'poverty', 'literacy', 'safe_water_2011', 'female_headed']
print(U[cols].describe().round(3).to_string())
print('missing per indicator:', U[cols].isna().sum().to_dict())
print('unmatched examples:', U[U.poverty.isna() | U.agri_workers_2011.isna()][['district', 'upazila']].head(15).values.tolist())
