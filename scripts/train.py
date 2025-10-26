import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import joblib

# === Load Data ===
data = pd.read_csv('../data/htru2.csv', header=None)
data.columns = [
    'Mean_IP', 'Std_IP', 'Kurtosis_IP', 'Skewness_IP',
    'Mean_DM', 'Std_DM', 'Kurtosis_DM', 'Skewness_DM', 'Target'
]

# === Features & Labels ===
X = data.drop('Target', axis=1)
y = data['Target']

# === Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# === Scaling ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Base Model ===
rf = RandomForestClassifier(random_state=42)

# === Hyperparameter Grid ===
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

# === Grid Search ===
grid = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=2)
grid.fit(X_train_scaled, y_train)

# === Save Best Model & Scaler ===
joblib.dump(grid.best_estimator_, '../models/random_forest_best.pkl')
joblib.dump(scaler, '../models/scaler.pkl')

# === Print Results ===
print("✅ Training Complete")
print("Best Parameters:", grid.best_params_)
print("Best F1 Score:", grid.best_score_)
