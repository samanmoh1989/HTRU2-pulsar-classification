from __future__ import annotations
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def build_model(name: str, class_weight='balanced', params: dict | None = None):
    """
    Build a classifier by name with sensible defaults.
    - logreg: LogisticRegression (supports class_weight)
    - rf: RandomForestClassifier (supports class_weight)
    - xgboost: XGBClassifier (uses scale_pos_weight externally if needed)
    - lgbm: LGBMClassifier
    """
    params = params or {}
    if name == 'logreg':
        return LogisticRegression(max_iter=1000, class_weight=class_weight, **params)
    if name == 'rf':
        return RandomForestClassifier(class_weight=class_weight, **params)
    if name == 'xgboost':
        # XGBoost ignores class_weight; use scale_pos_weight via params if desired.
        return XGBClassifier(eval_metric='logloss', use_label_encoder=False, **params)
    if name == 'lgbm':
        return LGBMClassifier(**params)
    raise ValueError(f"Unknown model name: {name}")
