# XGBoost feature order

The moneyline (`ML`) and totals (`UO`) trainers record the exact training columns in the saved booster JSON as the `nba_feature_contract` attribute. Version 1 contains `version`, `kind`, and the ordered `columns` list. The default training table is `dataset_2012-26`; trainers keep its feature order and exclude targets, scores, row indices, dates, and team identifiers. Moneyline excludes `OU`; totals places it before the two rest columns in the default table.

The live runner keeps its existing call signature but uses the named `frame_ml` instead of the unnamed array. At the boundary it recognizes the two identical home/away stat-header blocks from older live frames, adds `.1` to the away headers, and inserts the offered `OU` before `Days-Rest-Home` in the totals frame. Already suffixed headers retain their order. Both resulting frames must match their respective models exactly before either prediction runs. The runner does not reorder a frame to satisfy an artifact.

Legacy boosters are accepted only if their native ordered feature names match the live frame. Feature count alone cannot establish order. The runner ranks `Models/XGBoost_Models` candidates by modification time, then filename accuracy, then filename; it skips unverifiable or incompatible models and reports why on stderr. A lower-ranked compatible model can serve without replacing legacy files. If either model kind has no compatible candidate, the runner reports the rejection reasons and emits no predictions. Do not add inferred metadata to an old artifact. Calibration serialization and neural-network inputs are unchanged.

To compare a CSV header to the default training table, run for example:

```sh
python scripts/check_feature_alignment.py --xgb-only --frame-ml moneyline.csv --frame-uo totals.csv
```

CSV headers are compared literally, including order and duplicates; they should use the named layouts sent to XGBoost, not raw duplicate headers from the upstream live producer. `--use-live` applies the live adapter before comparing. Both trainers and the checker accept `--dataset-db PATH` to read an existing SQLite file and `--dataset TABLE` to select its table. They open the database read-only and do not create a missing file. The defaults remain `Data/dataset.sqlite` and `dataset_2012-26` for compatibility; they do not guarantee prior-day provenance. Pass `--xgb-ml-model` and `--xgb-uo-model` to check specific artifacts without fallback. Without explicit paths, the checker uses the runner's candidate ranking but compares against the dataset. It reports missing auto-discovered models without treating absence as a mismatch. It exits 1 for feature mismatches, invalid explicitly selected artifacts, or a model kind for which every discovered artifact is incompatible. Invalid input such as a missing dataset table exits 2.

Use `--xgb-only` for XGBoost rollout. It skips NN discovery and loading while still enforcing XGBoost feature order, and cannot be combined with `--nn-ml-model` or `--nn-uo-model` (exit 2). The default mode still checks NN artifacts: a load failure is reported without a traceback, both XGBoost checks still run, and the command exits 1.

## Roll out without overwriting legacy models

Before training, build a fresh SQLite dataset in a separate location with the current [retrospective pregame dataset builder](pregame-dataset.md). Confirm its coverage report and use only the output built with the exact prior-day cutoff and team-ID joins. Do not use the checked-in `Data/dataset.sqlite` or a copy of it. The alignment checker verifies feature order, not historical snapshot provenance.

From the project root in PowerShell, enter that rebuilt database path and stage new artifacts in a fresh directory. All training and alignment steps below use the same database and table. The example uses `--calibration none` so rollout does not depend on an existing calibration sidecar:

```powershell
$py = '.\.venv\Scripts\python.exe'
$inputDb = Read-Host 'Path to the freshly rebuilt prior-day SQLite dataset'
if ([string]::IsNullOrWhiteSpace($inputDb)) { throw 'A rebuilt dataset is required' }
$datasetDb = (Resolve-Path -LiteralPath $inputDb -ErrorAction Stop).Path
$legacyDb = (Resolve-Path -LiteralPath 'Data/dataset.sqlite' -ErrorAction Stop).Path
if ($datasetDb -eq $legacyDb -or -not (Test-Path -LiteralPath $datasetDb -PathType Leaf)) {
    throw 'Supply a separate, freshly rebuilt prior-day database file'
}
$table = 'dataset_2012-26'  # Set this to the rebuilt table name if different.
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $stage | Out-Null
& $py -B src/Train-Models/XGBoost_Model_ML.py --dataset-db $datasetDb --dataset $table --model-dir $stage --calibration none
if ($LASTEXITCODE -ne 0) { throw 'Moneyline training failed' }
& $py -B src/Train-Models/XGBoost_Model_UO.py --dataset-db $datasetDb --dataset $table --model-dir $stage --calibration none
if ($LASTEXITCODE -ne 0) { throw 'Totals training failed' }
$ml = Get-ChildItem -LiteralPath $stage -Filter '*_ML_*.json'
$uo = Get-ChildItem -LiteralPath $stage -Filter '*_UO_*.json'
if (@($ml).Count -ne 1 -or @($uo).Count -ne 1) { throw 'Expected one staged model per kind' }
& $py -B scripts/check_feature_alignment.py --xgb-only --dataset-db $datasetDb --dataset $table --xgb-ml-model $ml.FullName --xgb-uo-model $uo.FullName
if ($LASTEXITCODE -ne 0) { throw 'Staged models failed alignment' }
$target = (Resolve-Path 'Models/XGBoost_Models').Path
foreach ($model in @($ml, $uo)) {
    $destination = Join-Path $target ($model.BaseName + '_contract-v1.json')
    [System.IO.File]::Copy($model.FullName, $destination, $false)
}
& $py -B scripts/check_feature_alignment.py --xgb-only --dataset-db $datasetDb --dataset $table
if ($LASTEXITCODE -ne 0) { throw 'Installed XGBoost models failed alignment' }
```

`File.Copy(..., $false)` refuses to overwrite an existing destination. Before publishing replacements, the checker with auto-discovery reports both installed legacy boosters as having no stored feature order and exits 1. After adding compatible replacements, it can pass even if legacy files remain. A running process that already cached a compatible pair should be restarted to pick up newly published candidates.
