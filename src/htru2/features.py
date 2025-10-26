from __future__ import annotations
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def split_Xy(df: pd.DataFrame, target: str):
    """
    Split features/target. Ensures y is integer typed.
    """
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    return X, y

def get_scaler(name: str):
    """
    Return a scaler by name: 'standard', 'minmax', or None.
    """
    if name == 'standard':
        return StandardScaler()
    if name == 'minmax':
        return MinMaxScaler()
    return None
