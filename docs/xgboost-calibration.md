# XGBoost calibration artifacts

Both XGBoost trainers default to `--calibration sigmoid`; `isotonic` is also supported. They fit calibration on dates separate from training, early stopping, and the final test. Calibration saves `<model-stem>_calibration.pkl` next to the booster JSON. Keep the two files from the same run together. Use a fresh `--model-dir` for each training run so files from an earlier run cannot share an output name.

For intentional uncalibrated predictions, train with `--calibration none` and deploy only the resulting JSON, with no matching sidecar. The runner uses raw booster probabilities when the sidecar is absent. A present sidecar that cannot be read, has the wrong estimator or class order, or does not match the selected booster stops prediction rather than falling back to raw probabilities. Resolve the error before producing forecasts; do not remove an expected sidecar just to suppress it.

## Compatibility and trust

- A sidecar written with `__main__.BoosterWrapper` by an older trainer is not portable to the prediction process. Retrain with the current trainers; there is no legacy pickle migration. The current wrapper imports from `src.Utils.XGBoost_Calibration` in both processes.
- Use matching Python, XGBoost, scikit-learn, NumPy, and joblib versions on training and prediction hosts. Sidecars are not a stable interchange format; regenerate them when changing environments. The runner compares the serialized native booster embedded in the sidecar with the selected JSON model, including its feature metadata.
- Joblib sidecars are pickles and can execute code **before** the compatibility checks. Only load sidecars you generated locally in a trusted environment. Do not use bundled, downloaded, or otherwise untrusted pickles. Keep the runtime artifact directory under trusted deployment control; matching filenames and booster checks are not authenticity or safety guarantees.
