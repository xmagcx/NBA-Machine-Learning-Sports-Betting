# XGBoost trainer evaluation

`src/Train-Models/XGBoost_Model_ML.py` and `src/Train-Models/XGBoost_Model_UO.py` retain their existing dataset, seed, trial, split, and calibration CLI options. The existing targets and feature columns are unchanged.

`Date` must be present and contain valid ISO game dates (for example, `2025-01-02`) or ISO timestamps with that date prefix. Timestamp rows are grouped by the calendar date written in the input, without shifting it to UTC. Invalid or missing dates are rejected before training. All games on a date are kept together in every split.

The trainers reserve dates from newest to oldest for test, optional calibration, and final early-stopping validation. Each reservation takes 10% of the remaining distinct dates, rounded up and capped so that earlier roles still have enough dates. The oldest block is used for both the expanding-window hyperparameter search and the final booster fit. `--splits` must be at least 2; at least `splits + 3` distinct dates are needed without calibration, or `splits + 4` with calibration. With `--calibration none`, no dates are reserved for calibration.

In each CV fold and in the final fit, early stopping selects the round with the lowest validation multiclass log loss. XGBoost retains only the trees through that round. CV scoring, optional sigmoid or isotonic calibration, the final test, and the saved booster therefore do not use trees added after their model's selected round. The final validation block is not used for the search or calibration; the final test block is used only for the reported test metrics. The `_nb` suffix in the existing filename format still denotes the trial's boosting-round budget, not the retained round count.

These changes define the evaluation procedure, not an accuracy improvement. Small or class-imbalanced date blocks can still provide a weak calibration or test estimate. Existing artifacts and the production runner are unchanged.
