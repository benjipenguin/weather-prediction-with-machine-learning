# 🌦️ Atmospheric Forecasting System

A machine learning pipeline and interactive Streamlit web application designed to predict tomorrow's maximum temperature and rain occurrence using dual-target ensemble models.

---

## 📌 Project Overview

Predicting atmospheric conditions is a non-linear, time-series challenge. Instead of relying on a single estimator, this project utilizes a **Dual-Target Machine Learning Framework** combining linear and tree-based models with a backtesting engine to prevent data leakage.

### Key Features
* **Dual-Target ML Architecture**: Simultaneously predicts continuous output (Max Temperature in °C) via regression and binary output (Rain Likelihood) via soft-voting classification.
* **Rolling Feature Engineering**: Calculates 3-day and 14-day rolling averages alongside expanding seasonal metrics (`month_avg`, `day_avg`) to capture short- and long-term trends.
* **Time-Series Backtesting**: Uses walk-forward validation with 365-day step intervals over a decade of historical meteorological data.
* **Interactive Streamlit Dashboard**: Provides an interface for user-configured inputs with automated unit handling (Celsius inputs converted for model compatibility during inference).

---

## 🏗️ Architecture & Metrics

| Pipeline | Target Type | Models Ensembled | Primary Evaluation Metric |
| :--- | :--- | :--- | :--- |
| **Temperature Regressor** | Continuous (`°C` output) | Ridge Regression, Random Forest Regressor, HistGradientBoosting Regressor | **MAE:** ~4.72°F |
| **Rain Classifier** | Binary (`0 / 1`) | Scaled Logistic Regression, Random Forest Classifier, HistGradientBoosting Classifier | **Accuracy:** ~0.68 \| **Precision:** ~0.55 |

*Note: The voting ensembles utilize weighted aggregation `[1, 2, 2]` to give higher weight to non-linear tree-based models over linear baselines.*

---

## 📂 Repository Structure

```text
├── app.py              # Streamlit Web Application (UI)
├── predict.py          # ML Pipeline: Feature Engineering, Backtesting & Model Export
├── weather.csv         # Historical Meteorological Dataset
├── temp_model.pkl      # Serialized Voting Regressor
├── rain_model.pkl      # Serialized Voting Classifier
├── predictors.pkl      # Feature column mappings for inference
├── requirements.txt    # Project dependencies for cloud deployment
└── README.md           # Project Documentation