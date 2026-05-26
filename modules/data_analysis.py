import pandas as pd
import numpy as np
from scipy import stats

def read_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    return df

def detect_column_types(df: pd.DataFrame):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return {"numeric": numeric, "categorical": categorical}

def handle_missing(df: pd.DataFrame, strategy="drop"):
    if strategy == "drop":
        return df.dropna()
    elif strategy == "fill_mean":
        return df.fillna(df.mean(numeric_only=True))
    else:
        return df

def summary_statistics(df: pd.DataFrame):
    return df.describe(include='all')

def missing_value_report(df: pd.DataFrame):
    miss = df.isnull().sum()
    pct = (miss / len(df)) * 100
    return pd.DataFrame({"missing_count": miss, "missing_pct": pct})

def correlation_matrix(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.corr()

def detect_anomalies_zscore(df: pd.DataFrame, cols=None, threshold=3.0):
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not cols:
        return df.iloc[0:0]
    numeric_df = df[cols].dropna()
    if numeric_df.empty:
        return df.iloc[0:0]
    z = np.abs(stats.zscore(numeric_df))
    if z.ndim == 1:
        mask = z > threshold
    else:
        mask = (z > threshold).any(axis=1)
    return numeric_df.loc[mask].join(df.drop(columns=cols, errors='ignore'), how='left')

def dataset_context_summary(df: pd.DataFrame, max_rows=5):
    types = detect_column_types(df)
    summary = []
    summary.append(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    summary.append(f"Numeric columns: {', '.join(types['numeric']) if types['numeric'] else 'None'}")
    summary.append(f"Categorical columns: {', '.join(types['categorical']) if types['categorical'] else 'None'}")
    summary.append("Missing values:")
    miss = missing_value_report(df).sort_values('missing_count', ascending=False)
    summary.append(miss.head(max_rows).to_string())
    summary.append("Sample rows:")
    summary.append(df.head(max_rows).to_string())
    return "\n".join(summary)

def document_context_summary(text: str, max_length=500):
    """Generate context summary for documents"""
    words = len(text.split())
    sentences = len(text.split('.'))
    
    summary = [
        f"Document Length: {len(text)} characters, {words} words",
        f"Approximate Sentences: {sentences}",
        "Preview:",
        text[:max_length] + ("..." if len(text) > max_length else "")
    ]
    return "\n".join(summary)
