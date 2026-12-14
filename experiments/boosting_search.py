"""Extra experiment: can stronger boosting models and a wider search lower the error on random splits?

Compares XGBoost, LightGBM, scikit-learn's HistGradientBoosting and a wider search for scikit-learn's
GradientBoosting, with all eight inputs and without the redundant surface area input.

The error is measured with nested CV, as in main.ipynb section 6.3: the data is split into 10 outer folds, and
for each fold the whole randomized search (5-fold inner CV) runs on the other 9 folds only, so the test fold is
never seen while choosing the settings.

The results of the full run are in experiments/results/boosting_search.csv; they are not part of the final report.
The script only uses random splits, so it is not the "redundant inputs" test from the future work in main.ipynb section 9 and the final report (which drops both relative compactness and
surface area and uses grouped CV on unseen shapes).

Needs two extra packages: pip install xgboost lightgbm (on macOS also: brew install libomp).

The results are written to experiments/results/boosting_search.csv after every model, so an interrupted run keeps
the combinations that already finished (a new run replaces the file).

Run from any folder, for example from the repository root:
    python3 experiments/boosting_search.py                 # full run
    python3 experiments/boosting_search.py --n-iter 5 --outer-folds 1 --models xgboost   # quick check
"""

import argparse
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per model; the search runs settings in parallel

# joblib's worker pool (loky) replaces workers whose memory grows, which XGBoost and LightGBM often cause. The jobs of
# a replaced worker are run by the new one, so nothing is lost; only the warning about it is hidden here.
warnings.filterwarnings("ignore", message="A worker stopped while some jobs were given to the executor",
                        category=UserWarning)

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from xgboost import XGBRegressor

RANDOM_STATE = 42
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(REPO_ROOT, "data", "ENB2012_data.csv")
COLUMN_NAMES = {
    "X1": "relative_compactness", "X2": "surface_area", "X3": "wall_area", "X4": "roof_area",
    "X5": "overall_height", "X6": "orientation", "X7": "glazing_area", "X8": "glazing_area_distribution",
    "Y1": "heating_load", "Y2": "cooling_load",
}
FEATURES = list(COLUMN_NAMES.values())[:8]
TARGETS = ["heating_load", "cooling_load"]
FEATURE_SETS = {
    "all_inputs": FEATURES,
    "without_surface_area": [f for f in FEATURES if f != "surface_area"],
}

N_TREES = [300, 500, 1000, 2000, 3000]
SEARCH_SPACES = {
    "xgboost": (
        XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, tree_method="hist"),
        {
            "n_estimators": N_TREES,
            "learning_rate": loguniform(0.005, 0.3),
            "max_depth": [2, 3, 4, 5, 6, 8],
            "min_child_weight": [1, 2, 3, 5, 10],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": loguniform(1e-3, 10),
            "reg_alpha": loguniform(1e-4, 1),
        },
    ),
    "lightgbm": (
        LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, subsample_freq=1, verbose=-1),
        {
            "n_estimators": N_TREES,
            "learning_rate": loguniform(0.005, 0.3),
            "num_leaves": [7, 15, 31, 63],
            "max_depth": [-1, 3, 4, 6, 8],
            "min_child_samples": [2, 5, 10, 20],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": loguniform(1e-3, 10),
        },
    ),
    "hist_gradient_boosting": (
        HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False),
        {
            "max_iter": [300, 500, 1000, 2000],
            "learning_rate": loguniform(0.005, 0.3),
            "max_leaf_nodes": [7, 15, 31, 63],
            "max_depth": [None, 3, 4, 6, 8],
            "min_samples_leaf": [2, 5, 10, 20],
            "l2_regularization": loguniform(1e-4, 10),
        },
    ),
    "gradient_boosting_wide": (
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        {
            "n_estimators": [500, 1000, 2000, 3000],
            "learning_rate": loguniform(0.005, 0.3),
            "max_depth": [2, 3, 4, 5, 6, 8],
            "min_samples_leaf": [1, 2, 3, 5, 10],
            "subsample": [0.6, 0.8, 1.0],
            "max_features": [None, 0.8, 0.6],
        },
    ),
}


def load_data():
    df = pd.read_csv(DATA_FILE, sep=";", decimal=",").dropna(how="all").rename(columns=COLUMN_NAMES)
    return df


def make_search(name, n_iter):
    model, space = SEARCH_SPACES[name]
    return RandomizedSearchCV(
        model, space, n_iter=n_iter, scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=-1,
    )


def nested_mae(name, X, y, n_iter, outer_folds):
    """Mean test MAE over the outer folds, and the settings chosen in each fold."""
    outer = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)  # same outer folds as main.ipynb
    maes, settings = [], []
    for k, (train, test) in enumerate(outer.split(X)):
        if k >= outer_folds:
            break
        search = make_search(name, n_iter).fit(X.iloc[train], y.iloc[train])
        maes.append(np.abs(y.iloc[test].to_numpy() - search.predict(X.iloc[test])).mean())
        # Plain Python values, so the settings are written to the CSV as readable JSON
        settings.append({key: getattr(value, "item", lambda: value)() for key, value in search.best_params_.items()})
    return float(np.mean(maes)), float(np.std(maes)), settings


def save_rows(rows, path):
    """Write all rows so far to the CSV. Written to a temporary file first, so stopping the script while it saves
    cannot leave a half-written CSV behind."""
    tmp_path = path + ".tmp"
    pd.DataFrame(rows).to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def int_in_range(low, high):
    """argparse type: an integer between low and high (inclusive)."""
    def parse(text):
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}, got {value}")
        return value
    parse.__name__ = "integer"  # shown in argparse's "invalid integer value" message
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-iter", type=int_in_range(1, 10_000), default=200,
                        help="settings tried per search (default 200)")
    parser.add_argument("--outer-folds", type=int_in_range(1, 10), default=10,
                        help="outer folds to run, 1-10 (default 10)")
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES), choices=list(SEARCH_SPACES))
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    parser.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "experiments", "results", "boosting_search.csv"))
    args = parser.parse_args()

    df = load_data()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"Results are saved to {args.out} after every model.", flush=True)
    rows = []
    for target in args.targets:
        for feature_set in args.feature_sets:
            X = df[FEATURE_SETS[feature_set]]
            for name in args.models:
                start = time.time()
                mae, std, settings = nested_mae(name, X, df[target], args.n_iter, args.outer_folds)
                minutes = (time.time() - start) / 60
                rows.append({"target": target, "features": feature_set, "model": name,
                             "MAE_nested": round(mae, 3), "MAE_std": round(std, 3),
                             "outer_folds": args.outer_folds, "n_iter": args.n_iter,
                             "minutes": round(minutes, 2), "settings_fold1": json.dumps(settings[0])})
                save_rows(rows, args.out)
                print(f"{target:13s} {feature_set:21s} {name:23s} MAE {mae:.3f} ± {std:.3f}  ({minutes:.1f} min)",
                      flush=True)

    print(f"\nSaved {len(rows)} results to {args.out}")
    print("For comparison (main.ipynb, nested): gradient boosting 0.21 heating, 0.41 cooling.")


if __name__ == "__main__":
    main()
