# Code: SMDI downscaling and drought hazard (Objective 1)

These scripts reproduce the thesis analysis (version `outputs_v2_1`) and produce the revised results
in `outputs_v3/`. Run them in order from this folder.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_build_cell_table.py` | Cell-mean CHIRPS predictors for the 40 NASA POWER cells, SPI (1–12 months), PCI, PAI, lags, static variables, **new soil-moisture memory predictors**, SMDI (2001–2015 baseline) | `outputs_v3/cell_table.csv` |
| 2 | `02_model_experiments.py` | Exploratory LOYO experiments (RF / MLR / gradient boosting, seasonal vs pooled) and the GWETROOT rounding-noise test | `experiments_loyo.csv`, `noise_ceiling.csv` |
| 2b | `02b_final_model_selection.py` | Fair comparison of the thesis model and the revised model (LOYO with a 6-month buffer for pooled models; cell-wise CV) | `final_model_cv.csv`, `loyo_predictions_final.csv` |
| 3 | `03_downscale_and_hazard.py thesis` / `improved` | 0.05° predictors for 2001–2025, prediction, quantile mapping at the cell scale, hazard (frequency, severity, index, Jenks classes), year-bootstrap stability | `outputs_v3/<config>/hazard_<season>_<period>.tif`, `hazard_stability.csv`, `quantile_mapping_check.csv` |
| 4 | `04_figures_and_shap.py` | Thesis figures 4–12 for the revised model, SHAP, sensitivity table, robustness figure | `outputs_v3/figures/`, `shap_importance.csv`, `hazard_sensitivity.csv` |
| 5 | `05_compare_periods.py` | Thesis vs revised maps, 2001–2015 vs 2001–2025, split-half test, Table 11 | `hazard_consistency.csv`, `table11_cell_comparison.csv` |
| 6 | `06_update_doc.py` | Writes the revised numbers, text and figures into `Predefence_revised_v4.docx` (rebuilt from v2) | `../Predefence_revised_v4.docx` |
| 7 | `07_fetch_validation_data.py` | Samples FAO ASIS layers (historic drought frequency, seasonal VHI 2001–2015, phenology) through FAO's public WMTS GetFeatureInfo service (`fao_asis.py`); ~30 min | `outputs_v3/validation/asis_*.csv` |
| 8a | `08a_parse_cdmp_hotspots.py` | Reads the 213 drought-vulnerable upazilas (Rabi / Kharif-I / Kharif-II ranks) from the CDMP II (2013) report PDF | `validation/cdmp_drought_hotspots.csv` |
| 8 | `08_validation.py` | Independent validation: CDMP upazilas (AUC), absolute dryness, FAO ASIS frequency and VHI, BBS rice yields, documented drought years | `validation/validation_*.csv`, `figures/fig14_*`, `fig15_*` |
| 9 | `09_update_doc_validation.py` | Writes 4.10 and Section 5.5.7 (Table 14, Figure 14) with the hazard validations that measure the same property as the hazard (FAO ASIS frequency, INFORM drought exposure, CDMP drought years); summary, limitation and references (run after step 6) | `../Predefence_revised_v4.docx` |

| 11 | `11_accuracy_experiments.py`, `11b_model_experiments.py`, `11c_nested_tuning.py` | Accuracy experiments: extra predictors (regional/national rainfall, NDVI/LST, PET/Tmax), model types (regularized RF, ridge, monotonic boosting, seasonal-mean model) and nested tuning | `outputs_v3/accuracy_experiments.csv`, `model_experiments.csv`, `nested_tuning.csv` |

| 13 | `13_risk_indicators.py` | Exposure and vulnerability indicators for the 544 upazilas (WorldCover cropland, GMIA irrigation, GLW 4 livestock, census 2011, INFORM/BBS poverty, literacy, female-headed households); name matching of all tables | `risk_data/upazila_indicators.csv` |
| 14 | `14_risk.py` | Exposure and Vulnerability Indices, screening (Spearman, VIF), hazard per upazila, Risk = H × E × V, Jenks classes, variance shares, 14 sensitivity variants, robust hotspots, comparison with CDMP II and INFORM | `outputs_v3/risk/*.csv`, `figures/fig16–19` |
| 15 | `15_update_doc_risk.py` | Writes Sections 5.6–5.7, Tables 16–19, Figures 16–19 and the updated methods/limitations/references into the thesis (run after 06 and 09) | `../Predefence_revised_v4.docx` |
| 18 | `18_hazard_upazila_validation_priority.py` | Hazard Index classes at upazila level; final hazard validation (ASIS points/upazilas, INFORM exposure, risk vs INFORM risk); priority upazilas by dominant driver (Objective 3) | `risk/hazard_upazila*.csv`, `risk/priority_*.csv`, `validation/validation_hazard_final.csv`, `figures/fig14, fig15, fig20` |
| 19 | `19_update_doc_final.py` | Merged objectives (1.3), objective matrix, methods for upazila hazard (4.7) and priority typology (4.9), Sections 5.5.8 and 5.8 (Tables 15, 20, 21; Figures 15, 20), summary 5.9, bold run-in headings (run after 15) | `../Predefence_revised_v4.docx` |

| 20 | `20_make_slides_objective1.py` | Presentation slides for Objective 1 | `../Objective1_Slides.pptx` |
| 21 | `21_update_doc_v5.py` + `v5_text.py` | Report v5 from the hand-edited v4: revised text (title, abstract, chapters 1–5, new Chapter 6), BMD validation, new figures with borders, tables to text width, references and abbreviations | `../Predefence_revised_v5.docx` |
| 22 | `22_figures_v5.py` | Redrawn upazila maps (indicators 2 × 2 per page, one map per page for E, V and risk), Figure 19 as grouped bars, Figure 20 with grey non-priority upazilas | `figures/fig14–20*_v5.png`, `fig16a/b`, `fig17a/b`, `fig18_risk_*` |
| 23 | `23_export_gis_layers.py` | All map layers as GeoTIFF plus a GeoPackage/shapefile of the upazilas for ArcGIS | `../GIS_layers/` (see its README.txt) |
| 24 | `24_bmd_validation.py` | Downscaled SMDI against BMD station soil moisture (2003–2015 and 2016–2024) and the post-2015 shift | `validation/bmd_*.csv`, `figures/fig_bmd_validation.png` |
| 25 | `25_front_matter_appendix.py` | v6 from v5: CUET front matter (acceptance, declaration, acknowledgement, Bangla abstract, TOC with chapters and appendices), appendices A–G from the notebook | `../Predefence_revised_v6.docx` |
| 26 | `26_hazard_maps_v6.py` | Figures 8–13 redrawn with the compass rose of the study area map (`maptools.py`) | `figures/fig08–fig13` |
| 27 | `27_update_doc_v7.py` | v7 from the hand-edited v6: new map images, front-matter fixes, complete appendix | `../Predefence_revised_v7.docx` |
| – | `fetch_worldcover_cache.py` | Local copy of ESA WorldCover on the 0.002° grid (checked: 74,631 km² cropland in the upazilas) used by the notebook | `../risk_data/worldcover_2020_0.002deg.tif` |
| – | `word_refresh.ps1` | Word: update fields, TOC and lists, export PDF | `../Predefence_revised_v5.pdf` |

Document build order up to v4: `06 → 09 → 15 → 19`. v4 was then edited by hand, so v5 is built from v4:
`24 → 22 → 21`, then `word_refresh.ps1`. Do not rebuild v4 from v2, or the hand edits are lost.

### Risk input data (`../risk_data/`)

| File | Source |
|---|---|
| `bangladesh_uscb_202107.xlsx` | Census 2011 tables by upazila, U.S. Census Bureau via HDX (CC BY) |
| `inform_bgd_2022_admin3.xlsx` | INFORM Bangladesh sub-national risk index, upazila level (UN Bangladesh / MoDMR, via HDX, CC BY) |
| `glw4/*.tif` | FAO Gridded Livestock of the World 4, 2015 (Harvard Dataverse) |
| `gmia/gmia_v5_aei_pct.asc` | FAO Global Map of Irrigation Areas v5 |
| ESA WorldCover 2020 | read directly from the public AWS copy (no download needed) |
| `ocha_boundaries/` | OCHA administrative boundaries (reference only; the analysis uses the 544-upazila geoBoundaries layer) |

## BMD soil moisture (station data)

`16_organize_bmd_soil_moisture.py` turns the files in `../Soil Moisture/` into clean tables in
`../soil_moisture_organized/` (weekly wide/long, monthly, stations, availability, QC log, one Excel workbook).
Base = `Soil Moisture 062025.xlsx`; checked against the raw yearly BMD workbooks (98 % of shared values agree) and
gap-filled from them; every change is listed in `qc_log.csv`. See the README sheet of the workbook.

## Appendix notebook (code with outputs)

`appendix_notebook.py` is the whole analysis written as simple, commented notebook cells (`# %%` markers). It is executed
cell by cell in one Python session by `nbrunner.py`, which stores the printed output, tables and figures of every cell:

```powershell
. .\_env.ps1
& $PY nbrunner.py appendix_notebook.py ..\Appendix_Code_and_Outputs.ipynb      # ~45 min
& $PY 12_notebook_to_docx.py ..\Appendix_Code_and_Outputs.ipynb ..\Appendix_Code_and_Outputs.docx
```

The `.ipynb` opens with all outputs in Jupyter or Google Colab (upload it to the `code` folder on Google Drive; the first cell
holds the Colab set-up). Its results are written to `../outputs_notebook/` and reproduce the thesis tables. Inputs for the
validation are in `../validation_data/`.

Validation inputs kept in `outputs_v3/validation/`: the CDMP II report PDF, the BBS rice table PDF and its CSV
(`bbs_rice_national.csv`), and geoBoundaries upazila/district boundaries (BBS/OCHA 2020, `boundaries/`).
After steps 6 and 9, open the .docx in Word and press Ctrl+A, F9 to refresh the TOC, lists and caption numbers.

Shared code: `common.py` (I/O, SMDI, SPI, metrics) and `hazard_tools.py` (hazard index, Fisher–Jenks, bootstrap).

## Environment

The scripts were run with the Python 3.12 that ships with QGIS 3.44 (numpy 1.26, pandas 2.3,
scipy 1.13, GDAL 3.11, matplotlib 3.10), plus scikit-learn 1.5.2, joblib, shap 0.46 and
python-docx installed into `../.pylib`. In PowerShell:

```powershell
. .\_env.ps1
& $PY 01_build_cell_table.py
```

In Google Colab the same scripts run after `pip install scikit-learn shap python-docx gdal`
(set `ROOT` in `common.py` to the data folder).

## Hazard GeoTIFF bands (`outputs_v3/<config>/hazard_<season>_<period>.tif`)

1 frequency · 2 severity · 3 hazard index (mean of min–max normalised frequency and severity) ·
4 Jenks class (1 = Very Low … 5 = Very High) · 5 frequency × severity (mean drought magnitude per season).
NoData = −9999. `period` is `2001_2015` (main) or `2001_2025` (extension).

## Notes

* SPI uses the gamma distribution with the Thom (1958) maximum-likelihood approximation (standard
  McKee et al. SPI), fitted per calendar month on 2001–2015 for every cell and every pixel.
* Raster pixels of −9999 (outside the CHIRPS land area) are excluded when averaging over a cell footprint.
* Random seeds are fixed (42 for the models, 0 for the bootstrap), so results are reproducible.
