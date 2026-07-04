<p><strong>Built with:</strong><br>
<img src="https://img.shields.io/badge/Python-14354C?style=for-the-badge&logo=python&logoColor=3776AB" alt="Python">
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib">
<img src="https://img.shields.io/badge/Seaborn-1B1F3B?style=for-the-badge&logo=python&logoColor=76B5C5" alt="Seaborn">
</p>

# Customer Churn Prediction

## Overview
This project predicts customer churn using classification models trained on the Orange Telecom churn dataset (`churn-bigml-80.csv`). It covers data preprocessing, baseline model training, hyperparameter tuning, and model evaluation/comparison.

## Objectives
- Preprocess the data (encode categorical features, scale numeric features, train/test split)
- Train and compare three baseline classifiers: Logistic Regression, Decision Tree, Random Forest
- Tune each model with `GridSearchCV` (5-fold cross-validation, optimized for F1-score)
- Evaluate models using accuracy, precision, recall, and F1-score
- Identify the most important features driving churn

## Dataset
- **2,666 rows, 20 features** - customer account and usage data (call minutes, charges, plans, customer service calls, etc.)
- Target: `Churn` (binary — customer left or stayed)
- Preprocessing steps:
  - Dropped high-cardinality `State` column
  - Encoded `International plan` and `Voice mail plan` as binary
  - One-hot encoded `Area code`
  - 80/20 train/test split, stratified on the target
  - Features scaled with `StandardScaler` (fit on training data only, to avoid leakage)

## Models
Three classifiers were trained and compared, both as baselines and after hyperparameter tuning:
- **Logistic Regression** - tuned over `C` and `solver`
- **Decision Tree** - tuned over `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`
- **Random Forest** - tuned over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`

All models used `class_weight='balanced'` to account for class imbalance in the churn target.

## Results

| Model | Baseline F1 | Tuned F1 |
|---|---|---|
| Logistic Regression | _o.432_ | _0.427_ |
| Decision Tree | _0.639_ | _0.558_ |
| Random Forest | _0.794_ | _0.841_ |

**Best model:** _fill in (model name + F1-score)_

The tuned Random Forest's feature importances highlighted `Customer service calls`, `Total day charge`, `Total day minutes`, and `International plan` as the strongest predictors of churn.

## Visualizations
All plots are saved in the `plots/` folder:

| Plot | Description |
|---|---|
| `churn_distribution.png` | Class balance between churned and retained customers |
| `baseline_model_comparison.png` | Accuracy/Precision/Recall/F1 across baseline models |
| `confusion_matrices.png` | Confusion matrix for each baseline model |
| `baseline_vs_tuned_f1.png` | F1-score improvement after hyperparameter tuning |
| `feature_importance.png` | Top features driving churn, from the tuned Random Forest |

## Repository Structure
```
.
├── churn_prediction.ipynb        # Main notebook (preprocessing, modeling, tuning, evaluation)
├── churn-bigml-80.csv            # Raw input data
├── plots/
│   ├── churn_distribution.png
│   ├── baseline_model_comparison.png
│   ├── confusion_matrices.png
│   ├── baseline_vs_tuned_f1.png
│   └── feature_importance.png
└── README.md
```

## How to Run
1. Clone the repository:
   ```
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```
2. Install dependencies:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Launch Jupyter and run all cells in order:
   ```
   jupyter notebook churn_prediction.ipynb
   ```
   Plots will render inline and save automatically to `plots/`.
