import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# === Load Data & Model ===
data = pd.read_csv('../data/htru2.csv', header=None)
data.columns = [
    'Mean_IP', 'Std_IP', 'Kurtosis_IP', 'Skewness_IP',
    'Mean_DM', 'Std_DM', 'Kurtosis_DM', 'Skewness_DM', 'Target'
]

scaler = joblib.load('../models/scaler.pkl')
model = joblib.load('../models/random_forest_best.pkl')

# === Prepare Data ===
X = data.drop('Target', axis=1)
y = data['Target']
X_scaled = scaler.transform(X)

# === Predict ===
y_pred = model.predict(X_scaled)

# === Evaluation Metrics ===
print("📊 Classification Report:")
print(classification_report(y, y_pred))

# === Confusion Matrix ===
cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-Pulsar', 'Pulsar'], yticklabels=['Non-Pulsar', 'Pulsar'])
plt.title("Confusion Matrix — Random Forest (Tuned)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()
