🏠 Ames Housing Price Prediction
A machine learning pipeline for predicting house sale prices using the Ames Housing Dataset from Kaggle. This project covers the full ML workflow — from data preprocessing to model ensembling and Kaggle submission.

📌 Overview
The goal is to predict SalePrice for 1,459 houses given 79 features. The dataset is intentionally messy, with missing values, outliers, and correlated features — making it an ideal benchmark for real-world regression techniques.

🗂️ Project Structure
├── notebook.ipynb       # Main notebook with all steps
├── train.csv            # Training data (from Kaggle)
├── test.csv             # Test data (from Kaggle)
└── submission.csv       # Generated Kaggle submission file

⚙️ Pipeline
Step 1 — Target Variable

Visualized SalePrice distribution (right-skewed)
Applied np.log1p() transformation to normalize → LogSalePrice
Reversed with np.expm1() at prediction time

Step 2 — Preprocessing Pipeline
Built a ColumnTransformer with two sub-pipelines:
Feature TypeStepsNumericalSimpleImputer(median) → StandardScalerCategoricalSimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
Step 3 — Model Comparison (5-Fold CV)
ModelCV RMSERidge Regression~0.130Random Forest~0.145XGBoost~0.125
Step 4 — Hyperparameter Tuning
Used GridSearchCV to optimize:

Ridge — alpha
Ridge + PolynomialFeatures(degree=2) — alpha
Random Forest — max_depth
Lasso — alpha
KNeighborsRegressor — n_neighbors
SVR — C, kernel
XGBoost — n_estimators, learning_rate, max_depth, subsample

Step 5 — Ensemble
Combined the best linear model (Ridge + Polynomial Features) and best tree model (XGBoost) by averaging predictions:
pythonensemble_preds = (linear_preds + tree_preds) / 2
Because linear and tree models make different types of mistakes, the ensemble consistently outperforms either model individually.
Step 6 — Kaggle Submission

Predicted on test.csv using the fitted ensemble
Reversed log transformation: np.expm1(ensemble_preds)
Exported submission.csv with Id and SalePrice columns


🛠️ Tech Stack

Python 3
pandas, numpy
scikit-learn
XGBoost
matplotlib, seaborn


🚀 Getting Started

Clone the repo and install dependencies:

bashpip install pandas numpy scikit-learn xgboost matplotlib seaborn

Download train.csv and test.csv from Kaggle and place them in the project root.
Run notebook.ipynb from top to bottom.
Submit submission.csv to Kaggle.


📊 Key Takeaways

Log-transforming a skewed target variable significantly improves model performance
Sklearn Pipeline prevents data leakage during cross-validation
Ensembling diverse model families (linear + tree) almost always beats individual models
Cross-validation on the full dataset gives a more reliable estimate than a single train/test split
