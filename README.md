# Forest Fires — Burned Area Prediction

A machine learning project exploring whether weather conditions can predict
how much forest area a fire will burn, using the
[UCI Forest Fires dataset](https://archive.ics.uci.edu/dataset/162/forest+fires)
(Montesinho Natural Park, Portugal).

## Project objective

Predict `log_area` — the log-transformed burned area of a forest fire — from
weather and spatial features (temperature, humidity, wind, rain, and the
Canadian Forest Fire Weather Index components: FFMC, DMC, DC, ISI).

## Key finding

**No model tested — linear regression, Ridge, Lasso, subset selection, or a
tuned Random Forest — outperforms simply guessing the average burned area
for every fire.** The best model found (Ridge regression on a 2-feature
subset) achieves an R² of approximately **-0.08**, meaning it performs
*worse* than the naive baseline of always predicting the mean.

This is not a failure of method. Every standard technique in the toolkit was
tested, including non-linear models capable of capturing feature
interactions that linear models structurally cannot. The consistent result
across all of them points to a limitation in the **data**, not the
**modeling approach**: burned area depends heavily on factors this dataset
does not capture — firefighter response time, terrain, and wind direction
at the moment of ignition, among others. Weather conditions can signal fire
*risk*, but they don't predict how large a given fire will grow.

The value of this project is in the diagnostic process: recognizing when a
negative or near-zero result reflects a genuine data limitation rather than
a correctable bug, and verifying that conclusion across multiple
independent methods before accepting it.

## Project structure

```
forest_fires_project/
├── data/
│   └── fires.csv              # raw dataset
├── src/
│   ├── data_loading.py        # CSV loading, missing-value reporting
│   ├── preprocessing.py       # log-transform, summer flag, imputation, scaling
│   ├── feature_selection.py   # forward/backward sequential feature selection
│   ├── models.py              # LinearRegression, RidgeCV, LassoCV construction
│   ├── evaluation.py          # cross-validated MSE/R², plain-language R² summary
│   └── pipeline.py            # orchestrates the full end-to-end workflow
├── main.py                    # entry point — run this to reproduce all results
└── requirements.txt
```

Each file in `src/` corresponds to one stage of the analysis. `pipeline.py`
ties them together in order; `main.py` is the only file meant to be run
directly.

## Setup

```bash
# from the project root
pip install -r requirements.txt
```

Tested with Python 3.10+. No GPU required — all models here are linear or
small-scale tree ensembles.

## Usage

Run the full pipeline from the **project root** (the folder containing
`main.py`, not inside `src/`):

```bash
cd forest_fires_project
python main.py
```

If you're using a conda environment, point to its Python explicitly:

```bash
cd forest_fires_project
/path/to/anaconda3/envs/your_env/bin/python main.py
```

This prints a comparison table (MSE and R², mean and standard deviation
across 5-fold cross-validation) for every model/feature-subset combination,
followed by a plain-language summary of the best one.

### Common mistake: running a module directly

Files inside `src/` (e.g. `preprocessing.py`) are **library modules**, not
scripts — they contain function definitions only, no `print()` statements
or `if __name__ == "__main__":` block. Running one directly produces no
output at all:

```bash
# This will not print anything — preprocessing.py has nothing to execute on its own
python src/preprocessing.py
```

It will also fail with `ModuleNotFoundError: No module named 'src'` if you
run `main.py` from inside the `src/` folder, since the import
`from src.pipeline import ...` only resolves correctly when Python is
invoked from the project root, where `src/` is a visible subfolder.

Always run `main.py`, and always run it from the project root.

### Using a custom dataset path

```bash
python main.py --data path/to/your/fires.csv
```

## What's inside the pipeline

1. **Preprocessing** (`preprocessing.py`)
   - Log-transforms `area` → `log_area` to address extreme right-skew and
     zero-inflation (about 48% of fires in this dataset burn 0 hectares).
   - Derives a binary `summer` flag from `month`.
   - Imputes missing weather values with KNN (`n_neighbors=3`), on the
     reasoning that fires under similar weather conditions should have
     similar missing-value patterns.
   - Standardizes all numeric features. **Order matters here**: imputation
     must happen before scaling, and scaling must happen after any feature
     expansion (e.g. polynomial features), not before — reversing this order
     was an earlier bug caught during development.

2. **Feature selection** (`feature_selection.py`)
   - Runs forward and backward `SequentialFeatureSelector` for subset sizes
     2, 4, 6, and 8, using plain `LinearRegression` as the scoring
     estimator.
   - **Caveat documented directly in the code**: these subsets are optimal
     under a *linear* assumption. They are not guaranteed to be the best
     feature subsets for non-linear models — confirmed in this project,
     where a Random Forest's feature importances did not agree with the
     linearly-selected subset.

3. **Model tuning** (`models.py`)
   - Tunes Ridge and Lasso regularization strength (`alpha`) via
     cross-validation over a **log-spaced** grid (`np.logspace`), not a
     linear one. This matters: alpha's effect on the loss function is
     multiplicative, so a linear grid wastes most of its candidates at the
     high end while under-sampling the low end. An earlier version of this
     project used `np.linspace` and got a tuned alpha pinned to the edge of
     the grid no matter how the range was widened — a symptom of searching
     the wrong region, not a converged optimum.
   - Lasso consistently collapses all coefficients to zero in this dataset,
     regardless of the alpha range searched. This isn't a bug: once
     coefficients hit zero, the cross-validation score becomes flat with
     respect to alpha (every larger value gives the same constant
     prediction), so the search has no interior minimum to find. It's a
     genuine property of the data — the available signal is too weak to
     survive any L1 penalty.

4. **Evaluation** (`evaluation.py`)
   - Reports both MSE and R² via 5-fold cross-validation.
   - R² is the more informative of the two here, because it's anchored to
     a meaningful zero point: 0 means "no better than predicting the
     average," letting you immediately see whether a model is doing
     anything useful at all — something a standalone MSE number can't tell
     you.
   - Includes `r2_as_plain_language()`, which translates an R² value into
     a sentence suitable for a non-technical audience (e.g. "the model
     performs X% worse than simply guessing the average").

## Models compared

| Model family | Feature sets tried |
|---|---|
| Linear Regression (unregularized) | Full feature set, forward/backward subsets (2, 4, 6, 8) |
| Ridge (tuned alpha) | Full feature set, forward/backward subsets (2, 4, 6, 8) |
| Lasso (tuned alpha) | Full feature set |

A Random Forest Regressor with hyperparameter grid search (`max_depth`,
`min_samples_leaf`, `n_estimators`, `max_features`) was also tested during
development. Its best configuration converged toward the *simplest*
allowed settings (shallow trees, large leaf size) and still underperformed
Ridge — consistent with the conclusion that the limitation is in the data's
available signal, not in model flexibility. It's omitted from this
pipeline since it added no value over the simpler models already included.

## Notes on the dataset

| Column | Meaning |
|---|---|
| `X`, `Y` | Spatial coordinates on a 9×9 grid map of the park (not lat/lon). |
| `month`, `day` | Month and day of week the fire was recorded. |
| `FFMC` | Fine Fuel Moisture Code — dryness of surface litter. |
| `DMC` | Duff Moisture Code — moisture of compact organic layers below the surface. |
| `DC` | Drought Code — long-term (weeks/months) drought indicator. |
| `ISI` | Initial Spread Index — combines wind speed and FFMC to estimate spread rate. |
| `temp` | Temperature (°C). |
| `RH` | Relative humidity (%). |
| `wind` | Wind speed (km/h). |
| `rain` | Rain in the last 30 minutes (mm). |
| `area` | Burned area (hectares) — the original target before log-transforming. |

`FFMC`, `DMC`, `DC`, and `ISI` are components of the Canadian Forest Fire
Weather Index system — they're related to each other by construction, not
independent signals.

## License / data source

Dataset: Cortez, P. and Morais, A. (2007), UCI Machine Learning Repository.
This project is for educational purposes.
