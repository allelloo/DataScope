"""Exploratory analysis helpers."""
import numpy as np
import pandas as pd


def get_summary(df):
    numeric_positions = [i for i in range(df.shape[1]) if pd.api.types.is_numeric_dtype(df.iloc[:, i])]
    if not numeric_positions:
        return pd.DataFrame()
    rows, labels = [], []
    for pos in numeric_positions:
        series = df.iloc[:, pos].replace([np.inf, -np.inf], np.nan).dropna()
        modes = series.mode(dropna=True).tolist() if not series.empty else []
        # Pandas std() uses ddof=1: sample standard deviation.
        rows.append({"mean": series.mean(), "median": series.median(), "std": series.std(ddof=1),
                     "min": series.min(), "max": series.max(), "mode": modes})
        labels.append(str(df.columns[pos]))
    return pd.DataFrame(rows, index=labels, columns=["mean", "median", "std", "min", "max", "mode"]).round(3)


def get_group_analysis(df, group_col, value_col, aggregations=None, limit=None):
    aggregations = aggregations or ["count", "mean", "median", "min", "max"]
    allowed = {"count", "rows", "sum", "mean", "median", "min", "max", "std", "nunique"}
    invalid = set(aggregations) - allowed
    if invalid: raise ValueError(f"Unsupported aggregations: {sorted(invalid)}")
    if group_col not in df or value_col not in df: raise ValueError("Selected column does not exist.")
    if df.columns.duplicated().any(): raise ValueError("Rename duplicate column headers before running column-based group analysis.")
    if any(a in aggregations for a in ("mean", "median", "sum", "std")) and not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError("Mean, median, sum and standard deviation require a numeric measure.")
    grouped = df.groupby(group_col, dropna=False, sort=False)
    value_aggs = [a for a in aggregations if a != "rows"]
    result = grouped[value_col].agg(value_aggs) if value_aggs else pd.DataFrame(index=grouped.size().index)
    if "rows" in aggregations:
        result["rows"] = grouped.size()
    sort_key = aggregations[0]
    result = result.sort_values(sort_key, ascending=False, na_position="last")
    if limit is not None: result = result.head(int(limit))
    return result.reset_index()


def get_relationship(df, a, b, include_missing=False):
    if a not in df or b not in df: raise ValueError("Selected column does not exist.")
    if df.columns.duplicated().any(): raise ValueError("Rename duplicate column headers before running column-based relationship analysis.")
    num = pd.api.types.is_numeric_dtype
    if num(df[a]) and num(df[b]):
        value = df[a].replace([np.inf, -np.inf], np.nan).corr(df[b].replace([np.inf, -np.inf], np.nan))
        return f"Pearson correlation: {value:.3f}" if pd.notna(value) else "Pearson correlation unavailable", df[[a,b]].describe().round(3)
    if num(df[a]) or num(df[b]):
        g, v = (b, a) if num(df[a]) else (a, b)
        return f"{v} statistics by {g}", df.groupby(g, dropna=include_missing)[v].agg(["count","mean","median"]).sort_values("count",ascending=False).head(30).round(3)
    left, right = df[a], df[b]
    if include_missing:
        left = left.astype("object").where(left.notna(), "(Missing)")
        right = right.astype("object").where(right.notna(), "(Missing)")
    return "Cross-tabulation (top 15 categories)", pd.crosstab(left, right, dropna=not include_missing).iloc[:15, :15]


def get_correlation(df):
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] < 2: return pd.DataFrame()
    return numeric.corr().round(3)


def get_observations(df):
    """Return concise deterministic observations derived only from the supplied frame."""
    observations = [f"Dataset contains {len(df):,} rows and {df.shape[1]:,} columns."]
    if df.size:
        missing = df.isna().sum(axis=0)
        if int(missing.sum()):
            pos = int(missing.to_numpy().argmax())
            observations.append(f"Column '{df.columns[pos]}' has the highest missing-value count ({int(missing.iloc[pos])}).")
        else:
            observations.append("No missing cells were detected.")
    observations.append(f"Exact duplicate rows: {int(df.duplicated().sum())}.")
    for pos in range(df.shape[1]):
        series = df.iloc[:, pos]
        if not pd.api.types.is_numeric_dtype(series):
            counts = series.value_counts(dropna=True)
            if not counts.empty:
                observations.append(f"Most frequent value in '{df.columns[pos]}' is '{counts.index[0]}' ({int(counts.iloc[0])} records).")
                break
    return observations
