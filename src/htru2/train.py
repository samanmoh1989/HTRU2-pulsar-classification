from __future__ import annotations
import argparse, yaml
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from joblib import dump

from htru2.data import load_csv
from htru2.features import split_Xy, get_scaler
from htru2.models import build_model

METRIC_FUNCS = {
    'roc_auc': roc_auc_score,
    'average_precision': average_precision_score,
    'f1': f1_score,
}

def main(config_path: str):
    # Load YAML config
    cfg = yaml.safe_load(Path(config_path).read_text())
    rng = np.random.default_rng(cfg.get('seed', 42))

    # Load data
    df = load_csv(cfg['paths']['raw'])
    X, y = split_Xy(df, cfg['target'])

    # Scaling
    scaler_name = cfg.get('scaler', 'standard')
    scaler = get_scaler(scaler_name)
    if scaler:
        X = scaler.fit_transform(X)
    else:
        X = X.values

    # Split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=cfg.get('test_size', 0.2),
        stratify=y, random_state=cfg.get('seed', 42)
    )

    # Model
    model_cfg = cfg.get('model', {})
    model_name = model_cfg.get('name', 'xgboost')
    params = model_cfg.get('params', {})

    class_weight = None
    if cfg.get('class_weight', 'none') == 'auto' and model_name in ('logreg', 'rf'):
        class_weight = 'balanced'

    model = build_model(model_name, class_weight=class_weight, params=params)

    # Optional CV on train
    cv_cfg = cfg.get('cv', {})
    if cv_cfg.get('stratified', True):
        kf = StratifiedKFold(n_splits=cv_cfg.get('n_splits', 5),
                             shuffle=cv_cfg.get('shuffle', True),
                             random_state=cfg.get('seed', 42))
        scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='roc_auc')
        print(f"CV roc_auc (mean±std): {scores.mean():.4f} ± {scores.std():.4f}")

    # Fit
    model.fit(X_train, y_train)

    # Validate
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_valid)[:, 1]
    else:
        y_prob = model.decision_function(X_valid)

    metrics = {}
    for m in cfg.get('metrics', ['roc_auc', 'average_precision', 'f1']):
        if m in ('roc_auc', 'average_precision'):
            metrics[m] = METRIC_FUNCS[m](y_valid, y_prob)
        else:
            y_pred = (y_prob >= 0.5).astype(int)
            metrics[m] = METRIC_FUNCS[m](y_valid, y_pred)

    print("Validation metrics:", {k: float(v) for k, v in metrics.items()})

    # Save artifacts
    model_dir = Path(cfg['paths']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    dump(model, model_dir / 'model.joblib')
    if scaler:
        dump(scaler, model_dir / 'scaler.joblib')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    args = parser.parse_args()
    main(args.config)
