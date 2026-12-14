# Energy Efficiency of Residential Buildings

Machine learning project for EE 311 (Intro. to AI, Machine Learning and Data Science).

The goal is to predict a building's **heating load** and **cooling load** from 8 design parameters: relative compactness, surface area, wall area, roof area, overall height, orientation, glazing area and glazing area distribution.

The project uses the [Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency) (768 simulated buildings) from Tsanas & Xifara (2012). It compares six regression models, tunes the best ones, and checks the results against the reference paper. It also tests the models on building shapes that were not seen during training.

## Structure
```
main.ipynb          the full analysis, with saved outputs
data/               dataset (CSV used by the notebook, original Excel file)
requirements.txt    package versions used for the results (Python 3.14)
reports/            project plan, midterm and final reports (IEEE format, LaTeX and PDF)
  figures/          figures used in the reports
presentation/       slides and speaking notes
docs/               working plan, literature notes and results (WORKING_PLAN.md)
articles/           list of reference papers with links (PDFs not included)
make_submission.sh  builds the source code .zip for the course submission
experiments/        extra experiments after the final report (boosting models, Gaussian process) and their results
```

## How to run
1. Install the packages: `pip install -r requirements.txt`
2. Start Jupyter in this folder: `jupyter notebook main.ipynb`
3. Run all cells from top to bottom.

The full run takes about 17 minutes on an Apple M4 Pro. For a faster run, change `N_REPEATS` from 100 to 10 in
the first code cell; the mean absolute errors change by at most about 0.02. The random seed is fixed, so
repeated runs with the same package versions give the same results.

The reports compile with `pdflatex` from inside `reports/`.

The course submission `.zip` (built by `./make_submission.sh`) contains only the notebook, the data, this README,
`requirements.txt` and the license; the reports and slides are submitted separately, and the other folders are only
in the repository.

## Extra experiments (not in the reports)
Two scripts in `experiments/` try to lower the error on random splits further. Both use nested CV with the same outer
folds as `main.ipynb` §6.3, so the settings are never chosen on the test fold. Their results are in
`experiments/results/`; each script's docstring says how to run it.

| Model (nested MAE) | Heating load | Cooling load |
|---|---|---|
| `main.ipynb`: tuned gradient boosting (in the final report) | 0.21 | 0.41 |
| `boosting_search.py`: best of XGBoost, LightGBM, HistGradientBoosting | 0.176 | 0.277 |
| `gaussian_process.py`: Gaussian process, orientation and glazing distribution one-hot | **0.142** | **0.240** |
| `gaussian_process.py`, mean over 5 different outer splits (range) | 0.139 (0.133–0.147) | 0.233 (0.224–0.240) |

The Gaussian process gains most where the tree models are weakest: the four two-story shapes whose cooling load
depends on orientation, but not in one direction (§3.6). With numeric codes, orientations 2 and 5 are the furthest
apart, so the model treats them as the most different; with one-hot inputs all orientations are equally far apart.
Both inputs must be one-hot. A one-off check with plain 10-fold CV (same folds, Matern 1.5 kernel, not in the
scripts) gave:

| One-hot inputs | Heating MAE | Cooling MAE |
|---|---|---|
| none | 0.32 | 0.41 |
| glazing area distribution only | 0.31 | 0.36 |
| orientation only | 0.32 | 0.29 |
| both | 0.14 | 0.23 |

For heating, the error drops only when both are one-hot. Most of the gain is on the four orientation-sensitive shapes
(cooling MAE 0.59 → 0.35 there, 0.31 → 0.17 on the other shapes). The learned length scales of the one-hot columns
cannot be read one by one: orientation's are long, yet removing its one-hot encoding raises the error.

The boosting row is the best of 8 model and input combinations, so it is slightly optimistic. `boosting_search.py` needs two more
packages (`pip install xgboost lightgbm`); `gaussian_process.py` needs only `requirements.txt` (about 7 minutes for
one outer split).

## Data and license
The dataset is from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use it, cite:

> A. Tsanas and A. Xifara, "Accurate quantitative estimation of energy performance of residential buildings using
> statistical machine learning tools," *Energy and Buildings*, vol. 49, pp. 560–567, 2012.

The code in this repository is under the MIT License (see `LICENSE`).
