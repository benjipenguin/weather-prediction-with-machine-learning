import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------
# 1. DATA INGESTION & CLEANING
# ---------------------------------------------------------
weather = pd.read_csv(r"C:\Users\JAITRA\Downloads\weather.csv", index_col="DATE")
null_pct = weather.apply(pd.isnull).sum() / weather.shape[0]
valid_columns = weather.columns[null_pct < .05]

weather = weather[valid_columns].copy()
weather.columns = weather.columns.str.lower()
weather = weather.ffill()

weather.index = pd.to_datetime(weather.index)

# ---------------------------------------------------------
# 2. DUAL-TARGET CREATION
# ---------------------------------------------------------
weather["target_temp"] = weather.shift(-1)["tmax"]
weather["target_rain"] = (weather.shift(-1)["prcp"] > 0).astype(int)
weather = weather.ffill()

# ---------------------------------------------------------
# 3. ADVANCED FEATURE ENGINEERING (Time-Series)
# ---------------------------------------------------------
def pct_diff(old, new):
    return (new - old) / old

def compute_rolling(weather, horizon, col):
    label = f"rolling_{horizon}_{col}"
    weather[label] = weather[col].rolling(horizon).mean()
    weather[f"{label}_pct"] = pct_diff(weather[label], weather[col])
    return weather
    
rolling_horizons = [3, 14]
for horizon in rolling_horizons:
    for col in ["tmax", "tmin", "prcp"]:
        weather = compute_rolling(weather, horizon, col)

def expand_mean(df):
    return df.expanding(1).mean()

for col in ["tmax", "tmin", "prcp"]:
    weather[f"month_avg_{col}"] = weather[col].groupby(weather.index.month, group_keys=False).apply(expand_mean)
    weather[f"day_avg_{col}"] = weather[col].groupby(weather.index.day_of_year, group_keys=False).apply(expand_mean)

weather = weather.iloc[14:,:]
weather = weather.fillna(0)
predictors = weather.columns[~weather.columns.isin(["target_temp", "target_rain", "name", "station"])]

# ---------------------------------------------------------
# 4. THE BACKTESTING ENGINE
# ---------------------------------------------------------
def backtest(weather, model, predictors, target_col, start=3650, step=365):
    all_predictions = []
    total_cycles = (weather.shape[0] - start) // step
    print(f"Executing {total_cycles} backtest training cycles...")
    
    for i in range(start, weather.shape[0], step):
        train = weather.iloc[:i,:]
        test = weather.iloc[i:(i+step),:]
        
        model.fit(train[predictors], train[target_col])
        preds = model.predict(test[predictors])
        preds = pd.Series(preds, index=test.index)
        
        combined = pd.concat([test[target_col], preds], axis=1)
        combined.columns = ["actual", "prediction"]
        combined["diff"] = (combined["prediction"] - combined["actual"]).abs()
        
        all_predictions.append(combined)
    return pd.concat(all_predictions)

# ---------------------------------------------------------
# 5. ENSEMBLE MODELING (The TUNED Capstone Architecture)
# ---------------------------------------------------------

print("\n⏳ Training TUNED Ensemble Regressor for Temperature...")
# 1. Tuned Temperature Models
rr = Ridge(alpha=1.0) 
rf_reg = RandomForestRegressor(n_estimators=150, min_samples_leaf=4, random_state=42, n_jobs=-1)
gb_reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, l2_regularization=0.1, random_state=42)

# Added Weights: Give more power to the tree models
ensemble_temp_model = VotingRegressor(estimators=[
    ('Ridge', rr),
    ('Random Forest', rf_reg),
    ('Hist Gradient Boosting', gb_reg)
], weights=[1, 2, 2])

temp_predictions = backtest(weather, ensemble_temp_model, predictors, target_col="target_temp", step=365)
print(f"🌡️ Temperature Ensemble MAE: {mean_absolute_error(temp_predictions['actual'], temp_predictions['prediction']):.2f}")
print(f"🌡️ Temperature Ensemble MSE: {mean_squared_error(temp_predictions['actual'], temp_predictions['prediction']):.2f}\n")


print("⏳ Training TUNED Ensemble Classifier for Rain...")
# 2. Tuned Rain Models
log_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
rf_clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=4, random_state=42, n_jobs=-1)
gb_clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, l2_regularization=0.1, random_state=42)

# Added Weights: Tree models generally handle weather classification better
ensemble_rain_model = VotingClassifier(estimators=[
    ('Logistic', log_clf),
    ('Random Forest', rf_clf),
    ('Hist Gradient Boosting', gb_clf)
], voting='soft', weights=[1, 2, 2])

rain_predictions = backtest(weather, ensemble_rain_model, predictors, target_col="target_rain", step=365)
rain_predictions["prediction_class"] = (rain_predictions["prediction"] > 0.5).astype(int)

print(f"🌧️ Rain Ensemble Accuracy: {accuracy_score(rain_predictions['actual'], rain_predictions['prediction_class']):.2f}")
print(f"🌧️ Rain Ensemble Precision: {precision_score(rain_predictions['actual'], rain_predictions['prediction_class'], zero_division=0):.2f}")

# ---------------------------------------------------------
# 6. FINAL TRAINING & EXPORT
# ---------------------------------------------------------

print("\n🧠 Finalizing training on the ENTIRE dataset for the Web App...")
# We fit the models on the full dataset so the app uses the most up-to-date patterns
ensemble_temp_model.fit(weather[predictors], weather["target_temp"])
ensemble_rain_model.fit(weather[predictors], weather["target_rain"])

print("💾 Saving models for the Streamlit app...")
# Save the trained models to your folder
joblib.dump(ensemble_temp_model, 'temp_model.pkl')
joblib.dump(ensemble_rain_model, 'rain_model.pkl')

# We also need to save the list of predictors so the app knows exactly what columns to feed the model
joblib.dump(list(predictors), 'predictors.pkl')
print("✅ Models saved successfully! You can now run app.py")