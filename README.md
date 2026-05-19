# classical-ml-portfolio

Four classical machine learning assignments from the BTS Masters in Big Data and AI Classical Data Analysis module, packaged together. Each notebook is a complete, runnable solution on a real dataset with a written conclusion.

The four problems span the standard supervised learning sweep: regression on continuous targets, classification with three different model families, ensemble methods, and a comparative regression study.

## Notebooks

### 01. Linear regression on e-commerce customer spend

`notebooks/01_linear_regression.ipynb`

Predict yearly spend per customer for an e-commerce business from session-level features (length of membership, time on app, time on website, average session length). Standard OLS via scikit-learn, residual diagnostics, coefficient interpretation, and a recommendation on where the business should invest.

What this proves: linear regression, train/test split, residual analysis, business-facing model interpretation.

Dataset: `data/Ecommerce_Customers.csv`.

### 02. Logistic regression, SVM, and a small neural network on bank marketing

`notebooks/02_logistic_svm_ann_classification.ipynb`

Predict whether a Portuguese bank's term-deposit marketing call will succeed, using customer demographics and contact history. Three model families compared head-to-head on the same data, with cross-validated metric reporting and a discussion of which works best for the business problem.

What this proves: logistic regression, SVMs (with kernels), feedforward neural networks, model comparison, choosing metrics that match the business cost of false positives and false negatives.

Dataset: `data/banking.csv`.

### 03. Random forest for employee attrition

`notebooks/03_random_forest_attrition.ipynb`

Predict which employees are likely to leave the company using IBM's HR attrition dataset. Random forest with hyperparameter tuning, feature importance for HR action, and a calibration check on the predicted probabilities.

What this proves: ensemble methods, feature importance for explainability, class imbalance handling, model calibration.

Dataset: `data/HR-Employee-Attrition.csv` (IBM HR Analytics Employee Attrition dataset).

### 04. Comparative regression on used car prices

`notebooks/04_regression_cars_pricing.ipynb`

A used-car dealership ("Cars Cars Cars") wants a pricing model. Systematic comparison of eight regression approaches from linear baseline through to ensembles, with rigorous cross-validation. The notebook is framed as a deliverable for the company's CTO.

What this proves: regression model selection, feature engineering on real used-car data (mixed numeric and categorical), model comparison done properly with the same CV splits, clear written recommendation.

Dataset: `data/cars_data.csv`.

## What this proves overall

- Regression and classification on real datasets.
- scikit-learn fluency: `train_test_split`, `Pipeline`, `GridSearchCV`, `cross_val_score`.
- Model comparison done correctly, with the same evaluation procedure across candidates.
- The classical-ML toolbox: linear and logistic regression, SVMs, neural networks (via `MLPClassifier`), random forests, gradient boosting.
- Domain-aware framing - each notebook ties the model back to the business question.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook notebooks/
```

The data files are small and ship with the repo, so the notebooks run without any external fetch.

## Repo layout

```
classical-ml-portfolio/
├── notebooks/
│   ├── 01_linear_regression.ipynb
│   ├── 02_logistic_svm_ann_classification.ipynb
│   ├── 03_random_forest_attrition.ipynb
│   └── 04_regression_cars_pricing.ipynb
├── data/
│   ├── Ecommerce_Customers.csv
│   ├── banking.csv
│   ├── HR-Employee-Attrition.csv
│   └── cars_data.csv
├── requirements.txt
└── README.md
```
