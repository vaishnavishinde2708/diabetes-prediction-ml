# Diabetes Prediction Using Machine Learning

## Project Overview

This project focuses on predicting the likelihood of diabetes using machine learning classification algorithms. It uses medical and demographic features to train and evaluate different models.

The project compares five machine learning algorithms using two feature sets (5 features and 8 features) to analyse their predictive performance.

## Machine Learning Models

The following five classification algorithms were implemented:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Decision Tree
- K-Nearest Neighbors (KNN)

## Project Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Handling missing values
4. Feature selection (5-feature and 8-feature sets)
5. Splitting data into training and testing sets
6. Model training and prediction
7. Model evaluation and comparison
8. 5-fold cross-validation
9. Performance visualization
10. Additional testing using synthetic data

## Synthetic Data Generation and Testing

Synthetic data was generated and used for additional model testing and performance evaluation.

The model's performance on synthetic data was compared with its performance on the original dataset to examine differences in predictive outcomes.

This experiment was conducted for academic purposes and does not represent independent clinical validation.

## Model Evaluation Metrics

The models were evaluated using the following performance metrics:

- Accuracy
- Diabetes Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- 5-Fold Cross-Validation

## Technologies and Libraries Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Project Folder Structure
Diabetes_Prediction_ML/
│
├── dataset/
│   ├── diabetesdata.csv
│   ├── diabetes_cleaned.csv
│   ├── synthetic_data.csv
│   ├── synthetic_data_cleaned.csv
│   └── synthetic_data_processed.csv
│
├── models/
│   └── diabetes_model.pkl
│
├── notebooks/
│
├── results/
│   ├── all_metrics_model_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── five_fold_cv_5_features.png
│   ├── five_fold_cv_5_features_results.csv
│   ├── five_fold_cv_8_features.png
│   ├── five_fold_cv_8_features_results.csv
│   ├── model_accuracy_comparison.png
│   ├── model_comparison.csv
│   ├── original_vs_synthetic_performance.png
│   ├── roc_curve.png
│   ├── synthetic_confusion_matrix.png
│   ├── synthetic_predictions.csv
│   ├── train_vs_test_5_features.png
│   ├── train_vs_test_8_features.png
│   └── train_vs_test_accuracy_results.csv
│
├── src/
│   ├── compare_all_models.py
│   ├── data_cleaning.py
│   ├── decision_tree.py
│   ├── five_fold_cross_validation.py
│   ├── knn_model.py
│   ├── logistic_regression.py
│   ├── model_evaluation_graphs.py
│   ├── original_synthetic_prediction_performance.py
│   ├── predict_diabetes.py
│   ├── random_forest.py
│   ├── svm.py
│   ├── synthetic_data_cleaning.py
│   ├── Test with valid range.py
│   ├── test_diabetes_model.py
│   └── train_vs_test_accuracy.py
│
├── .gitignore
├── README.md 
└── requirements.txt

Folder Description

dataset/ – Contains the original, cleaned and synthetic datasets.

models/ – Stores the trained machine learning model.

notebooks/ – Reserved for Jupyter notebooks.

results/ – Contains model comparison results, evaluation graphs and performance visualizations.

src/ – Contains Python scripts for data preprocessing, model training, prediction, testing and evaluation.

.gitignore – Specifies files and folders that should be excluded from Git tracking.

README.md – Provides an overview and documentation of the project.

requirements.txt – Lists the Python libraries required to run the project.



## Key Objectives

- To develop a machine learning-based diabetes prediction model.
- To compare the performance of five classification algorithms.
- To analyse the impact of using 5 features versus 8 features.
- To evaluate model performance using multiple evaluation metrics.
- To perform additional testing using synthetic data.

## Disclaimer

This project is developed for academic and educational purposes only. It is not intended for clinical diagnosis or medical decision-making.