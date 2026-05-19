# Machine Failure Prediction

A machine learning project that predicts industrial machine failures using operational sensor data. Compares 8 different ML algorithms and includes an interactive Streamlit dashboard.

## Overview

This project uses machine learning to predict whether a machine will fail based on operational parameters like temperature, rotational speed, torque, and tool wear. The dataset contains 10,000 machine operation records with various failure modes (tool wear, heat dissipation, power failure, overstrain, random failures).

## Features

- Comparison of 8 ML models: XGBoost, Random Forest, Gradient Boosting, SVM, Logistic Regression, KNN, Naive Bayes, Decision Tree
- Interactive Streamlit dashboard for real-time predictions
- Model evaluation with ROC curves, confusion matrices, and performance metrics
- Feature engineering (temperature differentials, mechanical load, tool wear thresholds)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/machine-failure-prediction.git
cd machine-failure-prediction

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

**Run the dashboard:**
```bash
streamlit run app.py
```

**Run CLI prediction:**
```bash
python3 predict_failure.py
```

## Dashboard

The Streamlit app has 5 tabs:
- **Predict**: Input parameters and get failure probability
- **Compare Models**: View metrics across all models
- **ROC Curves**: Model performance visualization
- **Feature Importance**: See which features matter most
- **Confusion Matrix**: Detailed prediction analysis

Includes pre-configured test scenarios (safe machine, high risk, borderline cases).

## Project Structure

```
├── data/                   # Dataset and preprocessed files
├── models/                 # Trained models (.pkl files)
├── notebooks/              # Jupyter notebooks (preprocessing, training)
├── screenshots/            # Dashboard screenshots
├── app.py                  # Streamlit dashboard
├── predict_failure.py      # CLI prediction script
└── requirements.txt        # Dependencies
```

## Technical Details

**Input Features:**
- Machine type (L/M/H quality variants)
- Air temperature, process temperature
- Rotational speed, torque
- Tool wear time

**Engineered Features:**
- Temperature differential
- Mechanical load (torque × speed)
- Tool wear threshold indicator

**Training:**
- 80/20 train/test split
- StandardScaler for feature scaling
- Focus on recall to minimize missed failures

## Dataset

10,000 synthetic machine operation records representing realistic industrial scenarios.
- 6 input features
- 5 failure type indicators
- Binary target (failure/no failure)
