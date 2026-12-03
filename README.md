# Agricultural drought risk in Bangladesh

**Season-specific agricultural drought risk at upazila level in Bangladesh, using a machine learning-downscaled
Soil Moisture Deficit Index (SMDI)**

Code and results of a Bachelor of Urban and Regional Planning (BURP) thesis, Department of Urban and Regional
Planning, Chittagong University of Engineering and Technology (CUET), 2026. Author: Shafiq Mahmud.

<p align="center">
  <img src="outputs_v3/figures/fig09_class_pre.jpg" width="32%" alt="Pre-monsoon drought hazard at 0.05 degrees">
  <img src="outputs_v3/figures/fig18_risk_pre.png" width="30%" alt="Pre-monsoon drought risk by upazila">
  <img src="outputs_v3/figures/fig20_priority_upazilas_v5.png" width="32%" alt="Priority upazilas by risk driver">
</p>
<p align="center"><sub>Pre-monsoon drought hazard (0.05°), pre-monsoon drought risk by upazila, and priority upazilas by dominant risk driver</sub></p>

## Objectives

1. Model and downscale the agricultural drought hazard with machine learning, and explain its drivers with SHAP.
2. Assess season-specific drought risk at upazila level by combining the hazard with exposure and vulnerability.
3. Identify priority upazilas by their dominant risk driver and derive season-specific recommendations.

## Method

| Step | What is done |
|---|---|
| SMDI | From NASA POWER root-zone soil wetness for 40 grid cells (0.5° × 0.625°), baseline 2001–2015 |
| Model | One Random Forest per season (pre-monsoon Mar–May, monsoon Jun–Sep, post-monsoon Oct–Feb) with 25 rainfall predictors from CHIRPS: SPI 1–12 months, lags, soil-moisture memory indices, PCI, PAI, terrain and soil |
| Validation of the model | Leave-one-year-out and cell-wise cross-validation; SHAP for predictor importance |
| Downscaling | Models applied at 0.05° (≈ 5 km), quantile mapping at the scale of the training cells |
| Hazard | Drought frequency and severity (SMDI ≤ −1.0, 2001–2015), Hazard Index, Jenks classes, 200-replicate year bootstrap |
| Independent validation | FAO ASIS historic drought frequency, INFORM drought exposure, documented drought years 2001 and 2009, BMD station soil moisture (9 stations) |
| Exposure and vulnerability | 4 + 4 indicators for 544 upazilas (cropland, agricultural population, rain-fed share, livestock; poverty, literacy, safe water, female-headed households), screened with Spearman correlation and VIF |
| Risk | Drought Risk Index = H × E × V, 14 sensitivity variants, stable hotspots |
| Priorities | Upazilas with High or Very High risk, typed as compound, hazard-led, exposure-led or vulnerability-led |

## Main results

| | Pre-monsoon | Monsoon | Post-monsoon |
|---|---|---|---|
| R², leave-one-year-out | 0.26 | 0.25 | 0.18 |
| R², cell-wise (unseen locations) | 0.56 | 0.48 | 0.55 |
| Spearman ρ with BMD station SMDI, 2003–2015 | 0.34 | 0.35 | 0.35 |
| Spearman ρ with FAO ASIS drought frequency (upazilas) | 0.30 | −0.09 | −0.15 |
| Upazilas with “Very High” hazard | 69 | 172 | 108 |
| Priority upazilas (risk High or Very High) | 111 | 175 | 121 |
| First-priority upazilas (stable in all 14 variants) | 14 | 6 | 7 |

- The NASA POWER soil wetness rises abruptly after 2015 (by 1.0–1.3 standard deviations), while CHIRPS rainfall and the
  BMD station soil moisture do not. The hazard therefore uses 2001–2015.
- The pre-monsoon hazard is highest in the north-centre (Bogra, Sirajganj, Gaibandha, Tangail, Jamalpur) and agrees with
  the independent references. The spatial patterns of the monsoon and post-monsoon hazard could not be confirmed.
- Exposure (55–68%) and vulnerability (28–33%) explain most of the spatial variance of risk. The most stable pre-monsoon
  hotspots are the char and floodplain upazilas of Jamalpur, Kurigram, Sherpur and Netrakona.

## Repository contents

| Folder / file | What it holds |
|---|---|
| [`code/`](code/) | Python scripts of every step, in numbered order (see [`code/README.md`](code/README.md)), and the notebook source `appendix_notebook.py` |
| [`Appendix_Code_and_Outputs.ipynb`](Appendix_Code_and_Outputs.ipynb) | The whole analysis as one executed notebook with all outputs (52 code cells); opens in Jupyter or Google Colab |
| [`outputs_v3/`](outputs_v3/) | Cross-validation and experiment tables, hazard rasters (`improved/`), validation results (`validation/`), risk and priority tables (`risk/`), figures (`figures/`) |
| [`outputs_notebook/`](outputs_notebook/) | Tables written by the notebook |
| [`GIS_layers/`](GIS_layers/) | Every map as GeoTIFF (0.05° hazard, 0.002° upazila layers) and an upazila GeoPackage and shapefile for ArcGIS or QGIS; see `GIS_layers/README.txt` |

Hazard GeoTIFF bands (`outputs_v3/improved/hazard_<season>_<period>.tif`): 1 frequency, 2 severity, 3 Hazard Index,
4 Jenks class (1 Very Low … 5 Very High), 5 frequency × severity. NoData = −9999. CRS: WGS 84 (EPSG:4326).

## Input data (not included)

The input data are public but are not redistributed here. They can be downloaded from the original sources:

| Data | Source |
|---|---|
| Root-zone soil wetness (GWETROOT), monthly | NASA POWER, <https://power.larc.nasa.gov> |
| Precipitation, monthly, 0.05° | CHIRPS v2.0 (Funk et al., 2015), via Google Earth Engine |
| Elevation and slope; sand and clay content | SRTM; OpenLandMap, via Google Earth Engine |
| Cropland 2020 | ESA WorldCover v100, <https://esa-worldcover.org> |
| Area equipped for irrigation | FAO Global Map of Irrigation Areas v5 |
| Livestock 2015 | FAO Gridded Livestock of the World 4 |
| Census 2011 tables; INFORM Bangladesh 2022 | Humanitarian Data Exchange, <https://data.humdata.org> |
| Upazila boundaries | geoBoundaries BGD ADM2/ADM3, <https://www.geoboundaries.org> |
| Historic agricultural drought frequency | FAO ASIS, <https://www.fao.org/giews/earthobservation/> |
| Station soil moisture | Bangladesh Meteorological Department (on request; only derived results are included here) |

## Running the code

The scripts were run with Python 3.12 (numpy, pandas, scipy, GDAL, scikit-learn 1.5, SHAP 0.46, matplotlib).

1. Download the input data and place them in the folder layout described in [`code/common.py`](code/common.py) and
   [`code/README.md`](code/README.md).
2. Run the scripts in numbered order, or run `appendix_notebook.py` / the notebook from top to bottom
   (`python code/nbrunner.py code/appendix_notebook.py Appendix_Code_and_Outputs.ipynb`, about 25 minutes).

Random seeds are fixed (42 for the models, 0 for the bootstrap), so the results are reproducible.

## Citation

If you use this code or the results, please cite:

> Mahmud, S. (2026). *Season-specific agricultural drought risk assessment at upazila level in Bangladesh using a machine
> learning-downscaled Soil Moisture Deficit Index* (BURP thesis). Department of Urban and Regional Planning, Chittagong
> University of Engineering and Technology, Bangladesh.
