from __future__ import annotations
from pathlib import Path
import pandas as pd

def load_csv(path: str | Path) -> pd.DataFrame:
    """
    Load a CSV into a DataFrame. Raises FileNotFoundError if missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path)

def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    """
    Save a DataFrame to CSV, creating parent directories if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
