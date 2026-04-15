"""
    python model.py

This creates:
    model_lr.pkl       — Linear Regression
    model_rf.pkl       — Tuned Random Forest
    model_svr.pkl      — Tuned SVR
    scaler.pkl         — StandardScaler (for SVR)
    model_data.pkl     — X, Y, X_test, Y_test, predictions, metrics
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import GridSearchCV #hypertuning, autmoatically finds best parameters
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


df = pd.read_csv('gld_price_data.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# Lag features
df['GLD_lag1'] = df['GLD'].shift(1)
df['GLD_lag2'] = df['GLD'].shift(2)
df['GLD_lag3'] = df['GLD'].shift(3)
df.dropna(inplace=True)

# Features and target
X = df.drop(['GLD'], axis=1)
Y = df['GLD']

# Time-based split (80/20)
split_index = int(len(df) * 0.8)
X_train = X[:split_index]
X_test  = X[split_index:]
Y_train = Y[:split_index]
Y_test  = Y[split_index:]

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ── Linear Regression 
print("\nTraining Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, Y_train)
lr_pred = lr.predict(X_test)

r2_lr   = r2_score(Y_test, lr_pred)
mae_lr  = mean_absolute_error(Y_test, lr_pred)
rmse_lr = np.sqrt(mean_squared_error(Y_test, lr_pred))
print(f"  R2: {r2_lr:.4f} | MAE: {mae_lr:.4f} | RMSE: {rmse_lr:.4f}")

# ── Random Forest 
print("\nTraining Random Forest with GridSearchCV (this may take a minute)...")
param_grid = {
    'n_estimators':    [100, 200],
    'max_depth':       [None, 5, 10],
    'min_samples_split': [2, 5],
    'min_samples_leaf':  [1, 2]
}
rf = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, Y_train)
best_model = grid_search.best_estimator_
print(f"  Best params: {grid_search.best_params_}")

tuned_predictions = best_model.predict(X_test)
r2_rf   = r2_score(Y_test, tuned_predictions)
mae_rf  = mean_absolute_error(Y_test, tuned_predictions)
rmse_rf = np.sqrt(mean_squared_error(Y_test, tuned_predictions))
print(f"  R2: {r2_rf:.4f} | MAE: {mae_rf:.4f} | RMSE: {rmse_rf:.4f}")

# ── SVR 
print("\nTraining SVR with GridSearchCV (this may take a few minutes)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

param_grid_svr = {
    'C':       [0.1, 1, 10, 100],
    'gamma':   ['scale', 0.1, 0.01, 0.001],
    'epsilon': [0.01, 0.1, 0.2]
}
svr = SVR(kernel='rbf')
grid_search_svr = GridSearchCV(estimator=svr, param_grid=param_grid_svr, cv=3, n_jobs=-1, verbose=1)
grid_search_svr.fit(X_train_scaled, Y_train)
best_svr = grid_search_svr.best_estimator_
print(f"  Best params: {grid_search_svr.best_params_}")

svr_pred = best_svr.predict(X_test_scaled)
r2_svr   = r2_score(Y_test, svr_pred)
mae_svr  = mean_absolute_error(Y_test, svr_pred)
rmse_svr = np.sqrt(mean_squared_error(Y_test, svr_pred))
print(f"  R2: {r2_svr:.4f} | MAE: {mae_svr:.4f} | RMSE: {rmse_svr:.4f}")

# ── Best model
comparison = pd.DataFrame({
    'Model':    ['Linear Regression', 'Tuned Random Forest', 'SVR'],
    'R2 Score': [r2_lr,  r2_rf,  r2_svr],
    'MAE':      [mae_lr, mae_rf, mae_svr],
    'RMSE':     [rmse_lr, rmse_rf, rmse_svr],
})
comparison['R2 Rank']  = comparison['R2 Score'].rank(ascending=False)
comparison['MAE Rank'] = comparison['MAE'].rank(ascending=True)
comparison['RMSE Rank']= comparison['RMSE'].rank(ascending=True)
comparison['Average Rank'] = (
    comparison['R2 Rank'] + comparison['MAE Rank'] + comparison['RMSE Rank']
) / 3

best_model_name = comparison.loc[comparison['Average Rank'].idxmin(), 'Model']
print(f"\nBest Model: {best_model_name}")

# ── Next day forecast 
last_row = X.tail(1)
if best_model_name == "Linear Regression":
    future_price = lr.predict(last_row)
elif best_model_name == "Tuned Random Forest":
    future_price = best_model.predict(last_row)
else:
    future_price = best_svr.predict(scaler.transform(last_row))

last_date = df.index[-1]
next_date = last_date + pd.Timedelta(days=1)
print(f"Predicted Next Day Gold Price: {future_price[0]:.4f}")
print(f"Forecast Date: {next_date.date()}")


print("\nSaving models...")
joblib.dump(lr,        'model_lr.pkl')
joblib.dump(best_model,'model_rf.pkl')
joblib.dump(best_svr,  'model_svr.pkl')
joblib.dump(scaler,    'scaler.pkl')

joblib.dump({
    'df':             df,
    'X':              X,
    'Y':              Y,
    'X_train':        X_train,
    'X_test':         X_test,
    'Y_train':        Y_train,
    'Y_test':         Y_test,
    'lr_pred':        lr_pred,
    'rf_pred':        tuned_predictions,
    'svr_pred':       svr_pred,
    'comparison':     comparison,
    'best_model_name':best_model_name,
    'future_price':   future_price[0],
    'next_date':      next_date,
    'feature_importance': pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False),
    'metrics': {
        'Linear Regression':   {'R2': r2_lr,  'MAE': mae_lr,  'RMSE': rmse_lr},
        'Tuned Random Forest': {'R2': r2_rf,  'MAE': mae_rf,  'RMSE': rmse_rf},
        'SVR':                 {'R2': r2_svr, 'MAE': mae_svr, 'RMSE': rmse_svr},
    }
}, 'model_data.pkl')

print(" Saved: model_lr.pkl, model_rf.pkl, model_svr.pkl, scaler.pkl, model_data.pkl")
print("Now run: python -m streamlit run app.py")
