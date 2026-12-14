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
experiments/        extra experiment: stronger boosting models with nested CV (not part of the reported results)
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

The script in `experiments/` is an optional extra and was not run for the results in the reports. It needs two more
packages (`pip install xgboost lightgbm`) and writes its results to `experiments/results/`; see its docstring for how
to run it.

## Data and license
The dataset is from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use it, cite:

> A. Tsanas and A. Xifara, "Accurate quantitative estimation of energy performance of residential buildings using
> statistical machine learning tools," *Energy and Buildings*, vol. 49, pp. 560–567, 2012.

The code in this repository is under the MIT License (see `LICENSE`).
