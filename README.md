# 🌤️ Next-Gen Weather Forecaster

An end-to-end Machine Learning pipeline and interactive Streamlit web application that predicts tomorrow's maximum temperature and rain likelihood using dual-target ensemble models.

---

## 📌 Project Overview

Predicting atmospheric conditions is a highly non-linear, time-series challenge. Instead of relying on a single algorithm, this project uses a **Dual-Target Ensemble Architecture** that combines linear and tree-based estimators with a backtesting evaluation engine to prevent data leakage.

### Key Features
* **Dual-Target Machine Learning**: Simultaneously predicts continuous output (Max Temperature) via regression and binary output (Rain Occurrence) via soft-voting classification.
* **Rolling Feature Engineering**: Implements 3-day and 14-day rolling averages alongside expanding seasonal metrics (`month_avg`, `day_avg`) to capture temporal trends.
* **Time-Series Backtesting**: Utilizes a walk-forward validation strategy with 365-day step intervals over a decade of historical weather data.
* **Interactive UI**: Built using Streamlit for instant predictions based on user-configured sliders and trend inputs.

---

## 🏗️ Architecture & Metrics

| Pipeline | Target Type | Models Ensembled | Primary Evaluation Metric |
| :--- | :--- | :--- | :--- |
| **Temperature Regressor** | Continuous (`°F`) | Ridge Regression, Random Forest Regressor, HistGradientBoosting Regressor | **MAE:** ~4.72°F |
| **Rain Classifier** | Binary (`0 / 1`) | Logistic Regression (Scaled), Random Forest Classifier, HistGradientBoosting Classifier | **Accuracy:** ~0.68 \| **Precision:** ~0.55 |

*Note: Ensembles utilize weighted voting `[1, 2, 2]` to prioritize non-linear tree-based models over linear baselines.*

---

## 📂 Repository Structure

```text
├── app.py              # Streamlit Web Application (UI)
├── predict.py          # ML Pipeline: Feature Engineering, Backtesting & Model Export
├── weather.csv         # Historical Meteorological Dataset
├── temp_model.pkl      # Serialized Voting Regressor
├── rain_model.pkl      # Serialized Voting Classifier
├── predictors.pkl      # Feature column mappings for inference
├── requirements.txt    # Project dependencies
└── README.md           # Project Documentation