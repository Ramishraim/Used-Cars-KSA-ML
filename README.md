# Used Cars Price Prediction (KSA)

This is a Machine Learning project developed in **Python (PyCharm)** to analyze and predict the prices of used cars in Saudi Arabia.

## Contents
- `knn.py` → Implements **K-Nearest Neighbors (KNN)** regression for predicting car prices.
- `Sv.py` → Implements **Support Vector Machine (SVM)** (classification variant).

## Features
- Loads and preprocesses the dataset (`UsedCars_KSA.csv`).
- Encodes categorical variables into numeric form.
- Splits the dataset into training and testing sets.
- Scales features using `StandardScaler`.
- Trains ML models (KNN and SVM).
- Evaluates models using metrics such as:
  - MAE, RMSE, R² (for regression)
  - Accuracy, Precision, Recall, F1 (for classification)

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/Ramishraim/Used-Cars-KSA-ML.git
   cd Used-Cars-KSA-ML
