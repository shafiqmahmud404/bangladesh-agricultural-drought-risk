"""Export every map of the report as GIS layers for ArcGIS / QGIS -> ../GIS_layers/

* 0.05 deg rasters (GeoTIFF, WGS 84) for the hazard maps (Figures 8-13).
* Upazila maps (Figures 14-20) as GeoTIFF on the 0.002 deg (~200 m) upazila grid, one file per map,
  and all upazila attributes together in one GeoPackage and one shapefile (better for labelling and tables in ArcGIS).
Class codes in the class rasters: 1 Very Low, 2 Low, 3 Moderate, 4 High, 5 Very High; NoData = -9999 (or 0 for classes).
"""
import os, shutil
import numpy as np, pandas as pd
from osgeo import gdal, ogr, osr
from common import p
from hazard_tools import jenks_breaks, classify, minmax

gdal.UseExceptions(); ogr.UseExceptions()
OUT = p('GIS_layers'); os.makedirs(OUT, exist_ok=True)
IMP = p('outputs_v3', 'improved'); RK = p('outputs_v3', 'risk')
SEAS = ['pre', 'mon', 'post']; NAMES = {'pre': 'premonsoon', 'mon': 'monsoon', 'post': 'postmonsoon'}
readme = []


def write(path, arr, gt, prj, nodata, dtype=gdal.GDT_Float32):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds = gdal.GetDriverByName('GTiff').Create(path, arr.shape[1], arr.shape[0], 1, dtype,
                                              options=['COMPRESS=DEFLATE', 'PREDICTOR=2' if dtype != gdal.GDT_Float32 else 'PREDICTOR=3', 'TILED=YES'])
    ds.SetGeoTransform(gt); ds.SetProjection(prj)
    b = ds.GetRasterBand(1); b.WriteArray(arr); b.SetNoDataValue(nodata); b.ComputeStatistics(False)
    ds = None


# ------------------------------------------------------------ 0.05 deg hazard rasters
for s in SEAS:
    ds = gdal.Open(os.path.join(IMP, f'hazard_{s}_2001_2015.tif')); gt, prj = ds.GetGeoTransform(), ds.GetProjection()
    F, S, H, C = [ds.GetRasterBand(i).ReadAsArray().astype(float) for i in (1, 2, 3, 4)]
    m = H != -9999
    d = os.path.join(OUT, '01_hazard_0.05deg')
    for arr, nm, fig in [(F, 'frequency', 'Fig 8'), (S, 'severity', 'Fig 8'), (H, 'hazard_index', 'Fig 8')]:
        write(os.path.join(d, f'{NAMES[s]}_{nm}_2001_2015.tif'), np.where(m, arr, -9999).astype('float32'), gt, prj, -9999)
        readme.append((fig, f'01_hazard_0.05deg/{NAMES[s]}_{nm}_2001_2015.tif', f'{nm.replace("_", " ")}, {NAMES[s]}'))
    write(os.path.join(d, f'{NAMES[s]}_hazard_class_2001_2015.tif'), np.where(m, C, 0).astype('uint8'), gt, prj, 0, gdal.GDT_Byte)
    readme.append(('Fig 8-11', f'01_hazard_0.05deg/{NAMES[s]}_hazard_class_2001_2015.tif', f'Hazard class (Jenks), {NAMES[s]}'))
    # Figure 12: product rule and frequency alone
    fn, sn = np.where(m, minmax(np.where(m, F, np.nan)), np.nan), np.where(m, minmax(np.where(m, S, np.nan)), np.nan)
    for arr, nm in [(fn * sn, 'product_rule'), (fn, 'frequency_alone')]:
        v = arr[m]; cl = np.zeros_like(F, dtype='uint8'); cl[m] = classify(v, jenks_breaks(v))
        write(os.path.join(OUT, '02_hazard_sensitivity_0.05deg', f'{NAMES[s]}_class_{nm}.tif'), cl, gt, prj, 0, gdal.GDT_Byte)
        readme.append(('Fig 12', f'02_hazard_sensitivity_0.05deg/{NAMES[s]}_class_{nm}.tif', f'Hazard class, {nm.replace("_", " ")}, {NAMES[s]}'))
    # Figure 13: bootstrap probability of Very High, and 2001-2025 class
    pv = np.load(os.path.join(IMP, f'p_veryhigh_{s}_2001_2015.npy')).astype('float32')
    if pv.shape != F.shape:
        full = np.full(F.shape, -9999, 'float32'); full[m] = pv.ravel()[:m.sum()] if pv.size >= m.sum() else -9999; pv = full
    write(os.path.join(OUT, '03_hazard_uncertainty_0.05deg', f'{NAMES[s]}_prob_very_high_bootstrap.tif'),
          np.where(m & (pv >= 0), pv, -9999).astype('float32'), gt, prj, -9999)
    readme.append(('Fig 13', f'03_hazard_uncertainty_0.05deg/{NAMES[s]}_prob_very_high_bootstrap.tif', f'Probability of Very High (200 bootstrap replicates), {NAMES[s]}'))
    d25 = gdal.Open(os.path.join(IMP, f'hazard_{s}_2001_2025.tif'))
    c25 = d25.GetRasterBand(4).ReadAsArray()
    write(os.path.join(OUT, '03_hazard_uncertainty_0.05deg', f'{NAMES[s]}_hazard_class_2001_2025.tif'),
          np.where(m, c25, 0).astype('uint8'), gt, prj, 0, gdal.GDT_Byte)
    readme.append(('Fig 13', f'03_hazard_uncertainty_0.05deg/{NAMES[s]}_hazard_class_2001_2025.tif', f'Hazard class from 2001-2025, {NAMES[s]}'))

# ------------------------------------------------------------ upazila layers
U = pd.read_csv(os.path.join(RK, 'risk_upazila.csv'))
prio = pd.read_csv(os.path.join(RK, 'priority_upazilas.csv'))
TYPES = ['Compound', 'Hazard-led', 'Exposure-led', 'Vulnerability-led', 'No dominant component']
for s in SEAS:
    U[f'Hcl_{s}'] = classify(U[f'H_{s}'].values, jenks_breaks(U[f'H_{s}'].values))
    d = prio[prio.season == {'pre': 'Pre-monsoon', 'mon': 'Monsoon', 'post': 'Post-monsoon'}[s]].set_index('uid')
    U[f'Pty_{s}'] = [TYPES.index(d.type[u]) + 1 if u in d.index else 0 for u in U.uid]   # 0 = not a priority
U['Ecl'] = classify(U.E.values, jenks_breaks(U.E.values)); U['Vcl'] = classify(U.V.values, jenks_breaks(U.V.values))
LAY = [('E_cropland_share', 'cropland_share', 'Fig 16a'), ('E_agri_pop_density', 'agri_worker_density', 'Fig 16a'),
       ('E_rainfed_share', 'rainfed_share', 'Fig 16a'), ('E_livestock_tlu_km2', 'livestock_tlu_km2', 'Fig 16a'),
       ('poverty', 'poverty_rate', 'Fig 16b'), ('literacy', 'literacy_rate', 'Fig 16b'),
       ('safe_water_2011', 'safe_water_access', 'Fig 16b'), ('female_headed', 'female_headed_hh', 'Fig 16b'),
       ('E', 'exposure_index', 'Fig 17a'), ('V', 'vulnerability_index', 'Fig 17b'),
       ('Ecl', 'exposure_index_class', 'Fig 17a'), ('Vcl', 'vulnerability_index_class', 'Fig 17b')]
for s in SEAS:
    LAY += [(f'H_{s}', f'{NAMES[s]}_hazard_index_upazila', 'Fig 14-15'), (f'Hcl_{s}', f'{NAMES[s]}_hazard_class_upazila', 'Fig 15'),
            (f'R_{s}', f'{NAMES[s]}_risk_index', 'Fig 18'), (f'class_{s}', f'{NAMES[s]}_risk_class', 'Fig 18'),
            (f'robust_{s}', f'{NAMES[s]}_stable_hotspot', 'Fig 18'), (f'Pty_{s}', f'{NAMES[s]}_priority_type', 'Fig 20')]
g = gdal.Open(p('risk_data', 'upazila_grid_002.tif')); upz = g.ReadAsArray(); gt, prj = g.GetGeoTransform(), g.GetProjection()
lut_n = int(upz.max()) + 1
for col, nm, fig in LAY:
    v = U.set_index('uid')[col].astype(float)
    is_class = col.startswith(('Hcl', 'class', 'Ecl', 'Vcl', 'Pty', 'robust'))
    lut = np.full(lut_n, -9999.0); lut[v.index.values] = v.values
    arr = lut[upz]; arr[upz == 0] = -9999
    sub = '05_upazila_classes_0.002deg' if is_class else '04_upazila_values_0.002deg'
    if is_class:
        arr = np.where(arr < 0, 255, arr).astype('uint8')
        write(os.path.join(OUT, sub, nm + '.tif'), arr, gt, prj, 255, gdal.GDT_Byte)
    else:
        write(os.path.join(OUT, sub, nm + '.tif'), arr.astype('float32'), gt, prj, -9999)
    readme.append((fig, f'{sub}/{nm}.tif', col))

# ------------------------------------------------------------ vector: GeoPackage and shapefile with all attributes
src = ogr.Open(p('validation_data', 'geoBoundaries-BGD-ADM3_simplified.geojson')); lyr = src.GetLayer()
keep = ['uid', 'upazila', 'district', 'area_km2', 'E_cropland_share', 'E_rainfed_share', 'E_agri_pop_density',
        'E_livestock_tlu_km2', 'poverty', 'literacy', 'safe_water_2011', 'female_headed', 'E', 'V', 'Ecl', 'Vcl'] + \
       [f'{a}_{s}' for s in SEAS for a in ['H', 'Hcl', 'R', 'class', 'robust', 'Pty']]
SHORT = {'E_cropland_share': 'crop_sh', 'E_rainfed_share': 'rainfed', 'E_agri_pop_density': 'agri_dens',
         'E_livestock_tlu_km2': 'tlu_km2', 'safe_water_2011': 'safewater', 'female_headed': 'female_hh', 'literacy': 'literacy',
         'poverty': 'poverty', 'area_km2': 'area_km2'}
srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
for drv, fn in [('GPKG', 'upazila_drought_risk.gpkg'), ('ESRI Shapefile', 'upazila_drought_risk.shp')]:
    path = os.path.join(OUT, '06_vector', fn); os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        ogr.GetDriverByName(drv).DeleteDataSource(path)
    ds = ogr.GetDriverByName(drv).CreateDataSource(path)
    out = ds.CreateLayer('upazila_drought_risk', srs, ogr.wkbMultiPolygon)
    names = []
    for c in keep:
        nm = SHORT.get(c, c)[:10]; names.append(nm)
        t = ogr.OFTString if c in ('upazila', 'district') else (ogr.OFTInteger if c.startswith(('uid', 'Hcl', 'class', 'robust', 'Pty', 'Ecl', 'Vcl')) else ogr.OFTReal)
        out.CreateField(ogr.FieldDefn(nm, t))
    Ui = U.set_index('uid')
    lyr.ResetReading()
    for k, f in enumerate(lyr, start=1):
        ft = ogr.Feature(out.GetLayerDefn()); geom = ogr.ForceToMultiPolygon(f.GetGeometryRef().Clone()); ft.SetGeometry(geom)
        if k in Ui.index:
            r = Ui.loc[k]
            for c, nm in zip(keep, names):
                val = k if c == 'uid' else r[c]
                if isinstance(val, (bool, np.bool_)):
                    val = int(val)
                ft.SetField(nm, val if isinstance(val, str) else (float(val) if ogr.OFTReal == out.GetLayerDefn().GetFieldDefn(out.GetLayerDefn().GetFieldIndex(nm)).GetType() else int(val)))
        out.CreateFeature(ft)
    ds = None
readme.append(('All upazila maps', '06_vector/upazila_drought_risk.gpkg (.shp)', 'All upazila attributes in one layer'))

# station points of the BMD validation
st = pd.read_csv(p('soil_moisture_organized', 'bmd_stations.csv'))
path = os.path.join(OUT, '06_vector', 'bmd_stations.gpkg')
if os.path.exists(path):
    ogr.GetDriverByName('GPKG').DeleteDataSource(path)
ds = ogr.GetDriverByName('GPKG').CreateDataSource(path); out = ds.CreateLayer('bmd_stations', srs, ogr.wkbPoint)
for nm, t in [('station', ogr.OFTString), ('station_id', ogr.OFTInteger), ('years', ogr.OFTInteger)]:
    out.CreateField(ogr.FieldDefn(nm, t))
for _, r in st.iterrows():
    ft = ogr.Feature(out.GetLayerDefn()); pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(float(r.lon_approx), float(r.lat_approx))
    ft.SetGeometry(pt); ft.SetField('station', r.station); ft.SetField('station_id', int(r.station_id)); ft.SetField('years', int(r.years_with_data))
    out.CreateFeature(ft)
ds = None
readme.append(('Fig 14 (BMD)', '06_vector/bmd_stations.gpkg', 'BMD soil moisture stations'))

# ------------------------------------------------------------ README
txt = ['GIS layers of the thesis (report v5). Coordinate system: WGS 84 (EPSG:4326).',
       'Class codes: 1 Very Low, 2 Low, 3 Moderate, 4 High, 5 Very High (0 or 255 = no data).',
       'Priority type (Pty): 0 not a priority, 1 Compound, 2 Hazard-led, 3 Exposure-led, 4 Vulnerability-led, 5 No dominant component.',
       'Stable hotspot (robust): 1 = High or Very High in the baseline and in all 14 sensitivity variants.',
       'Shapefile field names are shortened to 10 characters (see the GeoPackage for the same fields).',
       'Upazila rasters are on a 0.002 deg (about 200 m) grid; the upazila polygons give the same values as vectors.', '',
       'Figure | File | Content']
txt += [f'{a} | {b} | {c}' for a, b, c in readme]
open(os.path.join(OUT, 'README.txt'), 'w', encoding='utf8').write('\n'.join(txt))
print(len(readme), 'layers written to', OUT)
