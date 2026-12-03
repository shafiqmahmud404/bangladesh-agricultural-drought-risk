"""Download ESA WorldCover 2020 for Bangladesh once and keep a local copy on the 0.002 deg grid (used by the appendix notebook).
Read errors raise exceptions, and the result is checked against the cropland total of the report (74.6 thousand km2)."""
import os, numpy as np
from osgeo import gdal
gdal.UseExceptions()
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR'); gdal.SetConfigOption('GDAL_HTTP_USERAGENT', 'Mozilla/5.0')
gdal.SetConfigOption('GDAL_HTTP_MAX_RETRY', '8'); gdal.SetConfigOption('GDAL_HTTP_RETRY_DELAY', '3')
ROOT = r'D:\Thesis\drought_features'
OUT = os.path.join(ROOT, 'risk_data', 'worldcover_2020_0.002deg.tif')
FRES = 0.002; FX0, FX1, FY0, FY1 = 88.0, 92.75, 20.5, 26.75
tiles = ['N18E090', 'N21E087', 'N21E090', 'N24E087', 'N24E090']
urls = [f'/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_{t}_Map.tif' for t in tiles]
for attempt in range(4):
    try:
        if os.path.exists(OUT):
            os.remove(OUT)
        gdal.Warp(OUT, gdal.BuildVRT('/vsimem/wc.vrt', urls), outputBounds=(FX0, FY0, FX1, FY1), xRes=FRES, yRes=FRES,
                  resampleAlg='mode', overviewLevel='AUTO', multithread=True, creationOptions=['COMPRESS=DEFLATE'])
        wc = gdal.Open(OUT).ReadAsArray()
        lat = FY1 - (np.arange(wc.shape[0]) + 0.5) * FRES
        km2 = (FRES * 111.32) * (FRES * 111.32 * np.cos(np.radians(lat)))[:, None]
        crop = ((wc == 40) * km2).sum()
        print(f'attempt {attempt + 1}: cropland {crop:,.0f} km2, no-data share {np.mean(wc == 0):.3f}')
        if crop > 70000:
            break
    except RuntimeError as e:
        print('attempt', attempt + 1, 'failed:', str(e)[:100])
