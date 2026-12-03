"""Read raw values from FAO ASIS layers through the public WMTS GetFeatureInfo service.

FAO - Agricultural Stress Index System (ASIS), https://www.fao.org/giews/earthobservation/
(CC-BY-4.0). The GeoTIFFs themselves need a Google login, but GetFeatureInfo returns the stored
pixel value (JSON) for any location, so the layers are sampled at the centres of the 0.05 deg grid.
"""
import json, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = 'https://data.apps.fao.org/map/wmts/wmts'
LEVEL = 7                                    # 180/256/2**7 = 0.0055 deg per tile pixel (< 1 km ASIS pixel)
RES = 180.0 / 256 / 2 ** LEVEL


def tile_ij(lon, lat):
    px = (lon + 180.0) / RES; py = (90.0 - lat) / RES
    return int(py // 256), int(px // 256), int(px % 256), int(py % 256)   # row, col, i, j


def gfi(mapset, dims, lon, lat, retries=4):
    row, col, i, j = tile_ij(lon, lat)
    q = dict(layer=f'fao-gismgr/ASIS/mapsets/{mapset}', style='None', tilematrixset='EPSG:4326', tilematrix=LEVEL,
             tilerow=row, tilecol=col, format='image/png', service='WMTS', version='1.0.0', request='GetFeatureInfo',
             infoformat='application/json', i=i, j=j)
    q.update({f'dim_{k.lower()}': v for k, v in dims.items()})
    url = BASE + '?' + urllib.parse.urlencode(q)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=60) as r:
                js = json.loads(r.read().decode('utf8'))
            f = js.get('features') or []
            return float(f[0]['properties']['value']) if f else np.nan
        except Exception:
            time.sleep(2 * (k + 1))
    return np.nan


def sample(mapset, dims, lons, lats, workers=6):
    with ThreadPoolExecutor(workers) as ex:
        return np.array(list(ex.map(lambda xy: gfi(mapset, dims, *xy), zip(lons, lats))))


if __name__ == '__main__':
    # sanity check: crop land in Bangladesh, Bay of Bengal, Dhaka
    pts = [(89.0, 24.5), (89.4, 25.6), (90.0, 21.0), (90.4, 23.8), (88.6, 24.4)]
    for lon, lat in pts:
        print(lon, lat, 'HDF GS1 AL30:', gfi('HDF', dict(LCT='LC-C', SEASON='GS1', PAL='AL30'), lon, lat),
              'GS2:', gfi('HDF', dict(LCT='LC-C', SEASON='GS2', PAL='AL30'), lon, lat),
              'ASI 2009 GS1:', gfi('ASI-A', dict(YEAR='2009', SEASON='GS1', LCT='LC-C'), lon, lat))
