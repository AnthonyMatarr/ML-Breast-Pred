# Machine Learning Risk Prediction for 30-Day Complications After Breast Cancer Surgery

## Description

This project investigates the development of interpretable machine learning models for predicting major 30-day postoperative complications following mastectomy, mastectomy with immediate reconstruction, and delayed breast reconstruction or revision surgery in patients with breast cancer. Using a cohort of approximately 367,000 patients from the ACS-NSQIP registry, five model families (logistic regression, XGBoost, LightGBM, neural networks, and stacked ensembles) were developed using 2014–2023 data and temporally evaluated using 2024 data across 11 candidate outcomes.

Preliminary exploratory analyses, not included in this repository, examined how feature selection, temporal data coverage, and cohort composition affected predictive performance, with particular emphasis on clinically meaningful risk stratification. Further model development, temporal validation using 2025 ACS-NSQIP data, and benchmarking against the ACS-NSQIP Surgical Risk Calculator are planned.

## Associated Risk Calculator

PRO-Breast is a preliminary interactive deployment of calibrated gradient-boosted tree models for four postoperative outcomes:

- Any complication
- Serious complications
- Surgical site infection
- Unplanned reoperation

The currently deployed models are preliminary and pending further validation. The interface is available at [PRO-Breast](https://pro-breast.streamlit.app/).

### Features

- Outcome-specific risk prediction with interactive patient and surgical inputs
- Individualized, calibrated risk probabilities
- Risk stratification into four interpretable groups (Very Low, Low, Moderate, and High)
- Observed event rates and probability thresholds for each risk group
- Percentile rankings relative to the temporal evaluation cohort
- Individualized feature contributions visualized using regularized SHAP values
- Transparent handling of missing numerical inputs, with imputed values explicitly flagged and displayed

## Project Layout

### Included Directories

- `notebooks/`: End-to-end machine learning workflows
  - Data cleaning, preprocessing, hyperparameter tuning, training, evaluation, feature importance analysis, and figure/table generation
  - Requires access to relevant files in `data/` and `models/`
- `src/`: Reusable functions and project configuration
- `app/`: Risk calculator implementation
  - `base_app.py`: Main calculator interface
  - `.streamlit/`: Streamlit configuration and styling
  - `deployment_prep.ipynb`: Preparation of artifacts required for deployment
  - `display_functions.py`: Reusable interface components

### Omitted Directories

- `data/`: Raw and processed data, preprocessing pipelines
- `models/`: Trained and calibrated models for each outcome
- `logs/`: Hyperparameter tuning logs
- `results/`: Generated figures and tables

## Data Availability and Reproducibility

Patient-level ACS-NSQIP data are not included in this repository and must be obtained independently through [the appropriate data access process](https://www.facs.org/quality-programs/data-and-registries/acs-nsqip/). 

The repository provides the code used for data processing, model development, evaluation, and calculator implementation. Reproducing the analyses requires access to the necessary datasets and generation of the corresponding preprocessing and model artifacts.

Despite consistent random seeds throughout the project, minor numerical differences may arise across operating systems, hardware architectures, software environments, and numerical solvers.

## Installation

### Prerequisites
Ensure you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed on your system.

### Steps
1. Clone this repository with HTTPS or SSH:

- Using HTTPS (**recommended for simplicity**):
```
git clone https://github.com/AnthonyMatarr/ML-Breast-Pred.git
```
- Using SSH:
```
git clone git@github.com:AnthonyMatarr/ML-Breast-Pred.git
```
2. Navigate to project directory
```
cd ML-Breast-Pred
```
3. Sync environment from pyproject.toml and uv.lock files:
```
uv sync --locked
```

## Usage

1. Set `BASE_PATH` in `src/config.py` to the absolute path of the repository root.
2. Obtain the required data and place them in the appropriate directories.
3. Execute the notebooks in their numbered order.

Individual notebooks can also be executed independently, provided the required input data and artifacts from preceding stages are available.
    
## Modified Dependencies

This project uses a modified fork of [MLstatkit](https://github.com/Brritany/MLstatkit), extending its statistical evaluation functionality to include risk-group event rates, the integrated calibration index (ICI), and the Brier score.

The modifications are available in the [forked repository](https://github.com/AnthonyMatarr/MLstatkit), primarily in `MLstatkit/metrics.py` and `MLstatkit/ci.py`.

The modified dependency is installed through the project's locked environment using `uv sync --locked`.

## License
The project code is licensed under the MIT License. No patient-level data are included in this repository.


