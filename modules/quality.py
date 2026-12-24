"""Data quality profiling that safely supports duplicate column labels."""
import numpy as np
import pandas as pd
from modules.semantics import infer_column_roles


def _unique_labels(columns):
    seen, labels = {}, []
    for pos, label in enumerate(columns):
        key = str(label)
        seen[key] = seen.get(key, 0) + 1
        labels.append(key if seen[key] == 1 else f"{key} [duplicate {seen[key]}] (column {pos+1})")
    return labels


def quality_report(df):
    rows, total = len(df), df.size
    missing = df.isna().sum(axis=0).to_numpy()
    missing_pct = (missing / rows * 100) if rows else np.zeros(df.shape[1])
    unique, constants = [], []
    for pos in range(df.shape[1]):
        series = df.iloc[:, pos]
        try:
            count = int(series.nunique(dropna=True))
        except TypeError:
            count = int(series.astype(str).nunique(dropna=True))
        unique.append(count)
        if count <= 1:
            constants.append(_unique_labels(df.columns)[pos])
    labels = _unique_labels(df.columns)
    report = pd.DataFrame({"Column": labels, "Type": [str(df.dtypes.iloc[i]) for i in range(df.shape[1])],
                           "Missing": missing, "Missing %": np.round(missing_pct, 1), "Unique": unique})
    roles = infer_column_roles(df)
    id_names = set(roles.loc[roles["Role"] == "Identifier", "Column"].tolist())
    non_measure_names = set(roles.loc[roles["Role"].isin(["Identifier", "Numeric category", "Boolean"]), "Column"].tolist())
    outlier_rows = []
    for pos, col in enumerate(df.columns):
        series = df.iloc[:, pos]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series) or str(col) in non_measure_names:
            continue
        finite = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(finite) < 4:
            continue
        q1, q3 = finite.quantile(.25), finite.quantile(.75)
        iqr = q3 - q1
        if iqr == 0:
            count = int((finite != q1).sum())
            low = high = q1
        else:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((finite < low) | (finite > high)).sum())
        outlier_rows.append({"Column": str(col), "Outliers": count, "Lower IQR bound": low, "Upper IQR bound": high})
    return {"completeness": 100 * (1 - int(missing.sum()) / total) if total else 100.0,
            "duplicates": int(df.duplicated().sum()) if not df.empty else 0,
            "constant_columns": constants,
            "high_missing": [labels[i] for i, pct in enumerate(missing_pct) if pct > 40],
            "column_report": report, "role_report": roles, "domain_anomaly_report": domain_anomaly_report(df), "outlier_report": pd.DataFrame(
                outlier_rows, columns=["Column", "Outliers", "Lower IQR bound", "Upper IQR bound"]),
            "duplicate_column_names": [str(c) for c in df.columns[df.columns.duplicated(keep=False)]]}


def domain_anomaly_report(df):
    """Flag only transparent, named-domain rules; never auto-correct values."""
    findings = []
    rules = {
        "workexp": (0, 80, "Professional experience should be non-negative; values above 80 years need review."),
        "yearscode": (0, 80, "Years of coding should be non-negative; numeric values above 80 years need review. Text ranges such as '<1 year' should remain categorical until explicitly interpreted."),
        "age": (13, 100, "Numeric ages outside 13–100 need review; age bands stored as text are not evaluated here."),
        "convertedcompyearly": (0, 10_000_000, "Negative or exceptionally high annual compensation needs review; currency/context matters."),
        "compensation": (0, None, "Negative self-reported compensation needs review; upper limits depend on currency and reporting context."),
    }
    for pos, col in enumerate(df.columns):
        key = str(col).casefold().replace("_", "").replace(" ", "")
        rule = rules.get(key)
        if not rule:
            continue
        low, high, explanation = rule
        original = df.iloc[:, pos]
        text_values = original.astype("string").str.strip()
        numeric = pd.to_numeric(text_values, errors="coerce")
        mask = numeric.notna() & (numeric < low)
        if high is not None:
            mask |= numeric.notna() & (numeric > high)
        reason = explanation
        expected = f"{low} to {high}" if high is not None else f">= {low}"
        if key == "age" and (pd.api.types.is_object_dtype(original) or pd.api.types.is_string_dtype(original)
                             or isinstance(original.dtype, pd.CategoricalDtype)):
            scalar_age = numeric.notna() & text_values.str.fullmatch(r"\\d+(?:\\.0+)?", na=False)
            mask |= scalar_age
            if scalar_age.any():
                reason += " This survey field is normally represented as age bands; numeric-looking single ages need format review."
                expected = "Age-band labels (review scalar numbers)"
        if mask.any():
            sample = text_values[mask].head(10).tolist()
            findings.append({"Column": str(col), "Flagged values": int(mask.sum()),
                             "Expected review range": expected,
                             "Sample values": ", ".join(map(str, sample)),
                             "Reason": reason})
    return pd.DataFrame(findings, columns=["Column", "Flagged values", "Expected review range", "Sample values", "Reason"])
