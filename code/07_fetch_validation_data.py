"""Step 7 - Independent validation data: FAO ASIS (satellite Vegetation Health Index based).

Samples, at the centres of the study grid:
  HDF     Historic Agricultural Drought Frequency 1984-2025 (cropland, season GS1/GS2, >=30% / >=50% of
          cropland affected)                                               - 0.1 deg points
  MVHI-A  Weighted mean VHI of each growing season, 2001-2015 (GS1, GS2)   - 0.2 deg points
  PHE     start / end of season (dekads) for GS1 and GS2                   - 0.2 deg points
Writes outputs_v3/validation/asis_hdf.csv, asis_mvhi.csv, asis_phe.csv
Source: FAO - Agricultural Stress Index System (ASIS), https://www.fao.org/giews/earthobservation/ (CC-BY-4.0)
"""
import time
import numpy as np, pandas as pd
from common import *
from fao_asis import sample

OUT = p('outputs_v3', 'validation'); os.makedirs(OUT, exist_ok=True)
gt, _ = geotransform(); m = bd_mask()
rows, cols = np.where(m)
lon = gt[0] + (cols + 0.5) * gt[1]; lat = gt[3] + (rows + 0.5) * gt[5]


def pts(step):
    k = (rows % step == 0) & (cols % step == 0)
    return pd.DataFrame(dict(row=rows[k], col=cols[k], lon=lon[k], lat=lat[k]))


def run(fname, mapset, layers, P):
    path = os.path.join(OUT, fname)
    done = pd.read_csv(path) if os.path.exists(path) else P.copy()
    for name, dims in layers:
        if name in done:
            continue
        t = time.time()
        done[name] = sample(mapset, dims, done.lon.values, done.lat.values, workers=8)
        done.to_csv(path, index=False)                       # checkpoint after every layer
        print(f'{fname}: {name} ({len(done)} points, {time.time() - t:.0f}s, missing {done[name].isna().sum()})', flush=True)


P2 = pts(4)
run('asis_phe.csv', 'PHE', [(f'{st}_{gs}', dict(SEASON=gs, STAGE=st, LCT='LC-C')) for gs in ['GS1', 'GS2'] for st in ['SOS', 'EOS']], P2)
run('asis_hdf.csv', 'HDF', [(f'hdf_{gs}_{al}', dict(LCT='LC-C', SEASON=gs, PAL=al)) for gs in ['GS1', 'GS2'] for al in ['AL30', 'AL50']], pts(2))
run('asis_mvhi.csv', 'MVHI-A', [(f'vhi_{gs}_{y}', dict(YEAR=str(y), SEASON=gs, LCT='LC-C')) for gs in ['GS1', 'GS2'] for y in range(2001, 2016)], P2)
print('done')
