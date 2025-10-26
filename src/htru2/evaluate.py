from __future__ import annotations
import argparse, yaml
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix, classification_report
from joblib import load

from htru2.data import load_csv
from htru2.features import split_Xy

def main(config_path: str):
    cfg = yaml.safe_load(Path(config_path).read_text())

    # Load data
    df = load_csv(cfg['paths']['raw'])
    X, y = split_Xy(df, cfg['target'])

    # Load artifacts
    model = load(Path(cfg['paths']['model_dir']) / 'model.joblib')
    scaler_path = Path(cfg['paths']['model_dir']) / 'scaler.joblib'
    if scaler_path.exists():
        scaler = load(scaler_path)
        X = scaler.transform(X)
    else:
        X = X.values

    # Predict
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = model.decision_function(X)
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics
    print("ROC-AUC:", roc_auc_score(y, y_prob))
    print("PR-AUC:", average_precision_score(y, y_prob))
    print("F1:", f1_score(y, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))
    print("\nClassification Report:\n", classification_report(y, y_pred))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    args = parser.parse_args()
    main(args.config)
