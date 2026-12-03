# Sets up the QGIS-bundled Python (3.12) plus the local package folder .pylib
# Usage (PowerShell):  . .\code\_env.ps1 ; & $PY script.py
$QGIS = "C:\PROGRA~1\QGIS34~1.3"
$env:PYTHONHOME = "$QGIS\apps\Python312"
$env:PYTHONUTF8 = "1"
$env:GDAL_DATA = "$QGIS\apps\gdal\share\gdal"
$env:PROJ_DATA = "$QGIS\share\proj"
$env:PATH = "$QGIS\apps\Python312;$QGIS\apps\Python312\Scripts;$QGIS\bin;" + $env:PATH
$env:PYTHONPATH = "D:\Thesis\drought_features\.pylib"
$global:PY = "$QGIS\apps\Python312\python.exe"
