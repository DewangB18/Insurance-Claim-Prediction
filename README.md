# Insurance Claim Prediction using Machine Learning

## Project Overview

This project develops machine learning models to predict a binary target outcome using anonymized insurance data. It demonstrates data preprocessing, classification, model evaluation, model comparison, threshold analysis, feature importance, and business-oriented interpretation.

## Project Domain

Finance / Insurance / Machine Learning

## Problem Statement

The project document specifies a predictive model to support insurance marketing and customer analysis. The available dataset, however, contains a binary target associated with insurance claim occurrence rather than confirmed insurance-product purchase.

The implemented model therefore predicts the available claim-related target and does not directly estimate purchase propensity.

## Dataset

- Observations: 595,212
- Original columns: 59
- Target variable: `target`
- Identifier: `id`
- Features: Anonymized insurance predictors
- Target classes: 0 and 1
- Class imbalance: Approximately 96.36% Class 0 and 3.64% Class 1

## Machine Learning Models

1. Logistic Regression
2. Random Forest Classifier

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab

## Workflow

1. Dataset loading
2. Data inspection
3. Target distribution analysis
4. Missing-value indicator handling
5. Feature and target separation
6. Train-validation split
7. Preprocessing pipeline
8. Logistic Regression training
9. Random Forest training
10. Model evaluation
11. Model comparison
12. Threshold analysis
13. Feature importance
14. Business recommendations
15. Model saving

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Challenges

- Imbalanced target classes
- Special missing-value indicators
- Anonymized feature names
- Computational limitations
- Threshold selection
- Limitations of the available business target

## Project Files

- `Insurance_Claim_Prediction_Project.ipynb`: Main project notebook
- `model_comparison.csv`: Model evaluation results
- `feature_importance.csv`: Feature importance results
- `threshold_analysis.csv`: Threshold performance analysis
- `insurance_claim_model.joblib`: Saved candidate model

## Limitations

The dataset predicts claim occurrence rather than confirmed product purchases. Model performance does not demonstrate marketing conversion effectiveness. Further testing, fairness evaluation, calibration, business validation and evaluation on an untouched test set are required before deployment.

## Conclusion

The project demonstrates an end-to-end machine learning classification workflow for an imbalanced insurance dataset. Multiple models were trained and compared using relevant evaluation metrics. Threshold analysis and feature importance were used to support model interpretation. The saved candidate model and analytical results provide a foundation for further experimentation and validation.
