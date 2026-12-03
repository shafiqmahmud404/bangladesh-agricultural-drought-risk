# Agricultural drought risk in Bangladesh (code and results)

Code and results of a BURP thesis (Department of Urban and Regional Planning, CUET):
season-specific agricultural drought risk at upazila level in Bangladesh, using a Soil Moisture Deficit Index (SMDI)
downscaled with Random Forest.

**Steps of the analysis**

1. SMDI from NASA POWER root-zone soil wetness (40 cells, 2001–2015).
2. Seasonal Random Forest models with 25 rainfall predictors from CHIRPS, leave-one-year-out and cell-wise cross-validation, SHAP.
3. Downscaling to 0.05°, quantile mapping, and drought frequency, severity and Hazard Index for the pre-monsoon, monsoon and post-monsoon seasons.
4. Validation with FAO ASIS drought frequency, INFORM drought exposure, documented drought years and BMD station soil moisture.
5. Exposure and vulnerability indices for 544 upazilas and Drought Risk Index = H × E × V, with 14 sensitivity variants.
6. Priority upazilas, typed by their dominant risk driver.

## Contents

| Folder / file | What it holds |
|---|---|
| `code/` | Python scripts of every step (see `code/README.md` for the order) and the notebook source `appendix_notebook.py` |
| `Appendix_Code_and_Outputs.ipynb` | The whole analysis as one executed notebook, with all outputs; opens in Jupyter or Google Colab |
| `outputs_v3/` | Model tables, hazard rasters, validation results, risk and priority tables, figures |
| `outputs_notebook/` | Tables written by the notebook |
| `GIS_layers/` | All map layers as GeoTIFF, plus an upazila GeoPackage and shapefile for ArcGIS or QGIS (see its `README.txt`) |

## Data not included

The input data are public but are not redistributed here. Download them from the original sources:

- **NASA POWER** monthly root-zone soil wetness (GWETROOT): <https://power.larc.nasa.gov>
- **CHIRPS v2.0** monthly precipitation, via Google Earth Engine: <https://www.chc.ucsb.edu/data/chirps>
- **SRTM** elevation and **OpenLandMap** sand and clay content, via Google Earth Engine
- **ESA WorldCover 2020**: <https://esa-worldcover.org>
- **FAO GMIA v5** (irrigation) and **FAO GLW 4** (livestock)
- **Census 2011 tables** (U.S. Census Bureau) and **INFORM Bangladesh 2022**, via HDX: <https://data.humdata.org>
- **geoBoundaries** BGD ADM2/ADM3: <https://www.geoboundaries.org>
- **FAO ASIS** historic agricultural drought frequency: <https://www.fao.org/giews/earthobservation/>
- **BMD** station soil moisture: available from the Bangladesh Meteorological Department on request. The station data are not
  published here; only derived results are included (`outputs_v3/validation/bmd_*.csv`).

## Running the code

The scripts were run with Python 3.12 (numpy, pandas, scipy, GDAL, scikit-learn 1.5, SHAP 0.46, matplotlib).
Put the input data in the folder layout described in `code/common.py` and `code/README.md`, then run the scripts in
numbered order, or run the notebook from top to bottom. Random seeds are fixed, so the results are reproducible.
