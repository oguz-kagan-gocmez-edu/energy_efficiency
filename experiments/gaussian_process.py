"""Extra experiment: Gaussian process regression on random splits.

The largest errors of the tree models come from the four two-story shapes whose cooling load depends on orientation
(main.ipynb section 3.6). That effect does not go in one direction (codes 2 and 5 high, 3 and 4 low for shape 0.79),
so orientation and glazing area distribution are given to the model as one-hot categories here.

Model: a Gaussian process with an ARD kernel (one length scale per input), so it learns how fast the load changes
along each input. Its kernel settings are fitted on the training data by maximizing the marginal likelihood, so no
separate hyperparameter search is needed. The kernel type (Matern 1.5, Matern 2.5 or RBF) and whether surface area is
used are still choices, so they are made inside nested CV: for each outer fold, a 5-fold grid search on the other
9 folds picks them, and the chosen model is then tested on the outer fold. With the default seed the outer folds are
the same as in main.ipynb section 6.3 and experiments/boosting_search.py.

Results are written to experiments/results/gaussian_process.csv after every target and seed.

Run from any folder, for example from the repository root:
    python3 experiments/gaussian_process.py                      # outer folds of main.ipynb (seed 42), ~10 min
    python3 experiments/gaussian_process.py --seeds 42 0 1 2 3   # also check four other outer splits
"""

import argparse
import json
import os
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# A length scale that runs into its upper bound means the load hardly depends on that input. That is a valid fit,
# not a failure, so the optimizer's warning about it is hidden.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(REPO_ROOT, "data", "ENB2012_data.csv")
COLUMN_NAMES = {
    "X1": "relative_compactness", "X2": "surface_area", "X3": "wall_area", "X4": "roof_area",
    "X5": "overall_height", "X6": "orientation", "X7": "glazing_area", "X8": "glazing_area_distribution",
    "Y1": "heating_load", "Y2": "cooling_load",
}
FEATURES = list(COLUMN_NAMES.values())[:8]
TARGETS = ["heating_load", "cooling_load"]
CATEGORIES = {"orientation": [2, 3, 4, 5], "glazing_area_distribution": [0, 1, 2, 3, 4, 5]}
NUMERIC_WITH_SURFACE_AREA = ["relative_compactness", "surface_area", "wall_area", "roof_area", "overall_height",
                             "glazing_area"]
NUMERIC_WITHOUT_SURFACE_AREA = [c for c in NUMERIC_WITH_SURFACE_AREA if c != "surface_area"]
N_CATEGORY_COLUMNS = sum(len(levels) for levels in CATEGORIES.values())


def preprocessing(numeric):
    """Numeric inputs as they are, the two category inputs one-hot encoded."""
    return ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categories", OneHotEncoder(categories=list(CATEGORIES.values()), sparse_output=False), list(CATEGORIES)),
    ])


def kernels(n_inputs):
    """The candidate kernels, each with one length scale per input (ARD) and a noise term."""
    def with_scale_and_noise(base):
        return ConstantKernel(1.0) * base + WhiteKernel(1e-2)
    ones = np.ones(n_inputs)
    return [with_scale_and_noise(Matern(ones, nu=1.5)), with_scale_and_noise(Matern(ones, nu=2.5)),
            with_scale_and_noise(RBF(ones))]


def make_search(seed):
    """Grid search over kernel type and input set, scored by MAE with 5-fold CV."""
    pipeline = Pipeline([
        ("prep", preprocessing(NUMERIC_WITHOUT_SURFACE_AREA)),
        ("scale", StandardScaler()),
        ("gp", GaussianProcessRegressor(normalize_y=True, random_state=seed)),
    ])
    grid = [
        {"prep": [preprocessing(numeric)], "gp__kernel": kernels(len(numeric) + N_CATEGORY_COLUMNS)}
        for numeric in (NUMERIC_WITHOUT_SURFACE_AREA, NUMERIC_WITH_SURFACE_AREA)
    ]
    return GridSearchCV(pipeline, grid, scoring="neg_mean_absolute_error",
                        cv=KFold(n_splits=5, shuffle=True, random_state=seed), n_jobs=-1)


def describe(params):
    """Short name of the chosen candidate, e.g. 'Matern(nu=1.5), without surface area'."""
    base = params["gp__kernel"].k1.k2  # ConstantKernel * base + WhiteKernel
    kernel = f"Matern(nu={base.nu})" if isinstance(base, Matern) else "RBF"
    inputs = "with" if "surface_area" in params["prep"].transformers[0][2] else "without"
    return f"{kernel}, {inputs} surface area"


def nested_errors(X, y, seed):
    """Errors on each outer test fold, and the candidate chosen in each fold."""
    outer = KFold(n_splits=10, shuffle=True, random_state=seed)
    maes, mses, mres, chosen = [], [], [], []
    for train, test in outer.split(X):
        search = make_search(seed).fit(X.iloc[train], y.iloc[train])
        error = y.iloc[test].to_numpy() - search.predict(X.iloc[test])
        maes.append(np.abs(error).mean())
        mses.append((error ** 2).mean())
        mres.append(100 * np.abs(error / y.iloc[test].to_numpy()).mean())
        chosen.append(describe(search.best_params_))
    return maes, mses, mres, chosen


def save_rows(rows, path):
    """Write all rows so far, through a temporary file so an interrupted run cannot leave a half-written CSV."""
    tmp_path = path + ".tmp"
    pd.DataFrame(rows).to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42],
                        help="seeds of the outer 10-fold split; 42 gives the folds of main.ipynb (default: 42)")
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "experiments", "results", "gaussian_process.csv"))
    args = parser.parse_args()

    df = pd.read_csv(DATA_FILE, sep=";", decimal=",").dropna(how="all").rename(columns=COLUMN_NAMES)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"Results are saved to {args.out} after every target and seed.", flush=True)

    rows = []
    for seed in args.seeds:
        for target in args.targets:
            start = time.time()
            maes, mses, mres, chosen = nested_errors(df[FEATURES], df[target], seed)
            minutes = (time.time() - start) / 60
            rows.append({"target": target, "seed": seed,
                         "MAE_nested": round(float(np.mean(maes)), 3), "MAE_std": round(float(np.std(maes)), 3),
                         "RMSE": round(float(np.sqrt(np.mean(mses))), 3), "MRE": round(float(np.mean(mres)), 2),
                         "minutes": round(minutes, 2), "chosen": json.dumps(Counter(chosen))})
            save_rows(rows, args.out)
            print(f"seed {seed:3d}  {target:13s} MAE {np.mean(maes):.3f} ± {np.std(maes):.3f}  "
                  f"RMSE {np.sqrt(np.mean(mses)):.3f}  MRE {np.mean(mres):.2f} %  ({minutes:.1f} min)", flush=True)
            print(f"           chosen: {dict(Counter(chosen))}", flush=True)

    print(f"\nSaved {len(rows)} results to {args.out}")
    print("For comparison (nested, seed 42): main.ipynb gradient boosting 0.21 heating, 0.41 cooling;")
    print("experiments/boosting_search.py best 0.176 heating, 0.277 cooling.")


if __name__ == "__main__":
    main()
