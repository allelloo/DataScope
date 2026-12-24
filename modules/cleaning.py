"""Data cleaning utilities. All operations return copies and never mutate input."""
import numpy as np
import pandas as pd
from modules.semantics import infer_column_roles


def normalize_text(df):
    result = df.copy()
    for pos in range(result.shape[1]):
        series = result.iloc[:, pos]
        if (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series)
                or pd.api.types.is_bool_dtype(series)):
            continue
        if str(result.columns[pos]).lower().endswith("id"):
            continue
        cleaned = series.map(lambda v: v.strip() if isinstance(v, str) else v)
        keys = cleaned.map(lambda v: v.casefold() if isinstance(v, str) else v)
        try:
            common = cleaned.groupby(keys, dropna=False).agg(
                lambda values: values.value_counts().index[0] if not values.value_counts().empty else values.iloc[0]
            )
            result.iloc[:, pos] = keys.map(common)
        except (TypeError, ValueError):
            result.iloc[:, pos] = cleaned
    return result


def convert_type(df, column, target):
    result = df.copy()
    if result.columns.duplicated().any():
        raise ValueError("Rename duplicate column headers before converting a column type.")
    if column not in result.columns:
        raise ValueError(f"Column not found: {column}")
    before = result[column].notna().sum()
    if target == "Numeric":
        result[column] = pd.to_numeric(result[column], errors="coerce")
    elif target == "Date/Time":
        result[column] = pd.to_datetime(result[column], errors="coerce", format="mixed")
    elif target == "Category":
        result[column] = result[column].astype("category")
    elif target == "Text":
        result[column] = result[column].astype("string")
    else:
        raise ValueError(f"Unsupported target type: {target}")
    return result, int(before - result[column].notna().sum())


def infinity_profile(df):
    counts = {}
    for col in df.select_dtypes(include="number").columns:
        count = int(np.isinf(df[col].to_numpy(dtype=float, na_value=np.nan)).sum())
        if count:
            counts[str(col)] = count
    return counts


def clean_data(df, remove_duplicates=False, missing_action="Keep unchanged", outlier_action="Do nothing",
               normalize=False, infinity_action="Keep unchanged"):
    result = df.copy()
    notes = []
    if result.columns.duplicated().any() and (missing_action.startswith("Fill") or outlier_action != "Do nothing" or infinity_action != "Keep unchanged"):
        raise ValueError("Rename duplicate column headers before applying column-based fill, outlier, or infinity operations. Row deletion and duplicate-row removal remain safe.")
    if infinity_action != "Keep unchanged":
        numeric = result.select_dtypes(include="number").columns
        mask = pd.Series(False, index=result.index)
        for col in numeric:
            inf = np.isinf(result[col].to_numpy(dtype=float, na_value=np.nan))
            mask |= inf
            if infinity_action == "Replace with missing":
                result[col] = result[col].replace([np.inf, -np.inf], np.nan)
        if infinity_action == "Remove affected rows":
            before = len(result)
            result = result.loc[~mask].copy()
            notes.append(f"Removed {before-len(result)} rows containing infinite values.")
        elif infinity_action == "Replace with missing":
            notes.append("Replaced positive and negative infinity with missing values.")
        else:
            raise ValueError("Unsupported infinity handling strategy.")
    if normalize:
        result = normalize_text(result)
        notes.append("Trimmed spaces and unified letter case in text columns.")
    if remove_duplicates:
        before = len(result)
        result = result.drop_duplicates()
        notes.append(f"Removed {before-len(result)} duplicate rows.")
    if missing_action == "Drop rows with missing values":
        before = len(result)
        result = result.dropna(axis=0, how="any")
        notes.append(f"Removed {before-len(result)} rows containing one or more missing values.")
    elif missing_action in ("Fill numeric with mean", "Fill numeric with median"):
        for col in result.select_dtypes(include="number").columns:
            value = result[col].mean() if missing_action.endswith("mean") else result[col].median()
            if pd.notna(value):
                result[col] = result[col].fillna(value)
        notes.append(f"Filled numeric missing values using {missing_action.split('with ')[1]} where possible.")
    elif missing_action == "Fill all columns with mode":
        for pos in range(result.shape[1]):
            series = result.iloc[:, pos]
            modes = series.mode(dropna=True)
            if not modes.empty:
                result.iloc[:, pos] = series.fillna(modes.iloc[0])
        notes.append("Filled missing values with each column's most frequent value where available.")
    elif missing_action != "Keep unchanged":
        raise ValueError("Unsupported missing-value strategy.")
    role_profile = infer_column_roles(result)
    excluded = set(role_profile.loc[role_profile["Role"].isin(["Identifier", "Numeric category", "Boolean"]), "Column"].tolist())
    numeric = [c for c in result.select_dtypes(include="number").columns if str(c) not in excluded]
    if outlier_action != "Do nothing" and numeric:
        mask = pd.Series(True, index=result.index)
        for col in numeric:
            finite = result[col].replace([np.inf, -np.inf], np.nan).dropna()
            if finite.empty:
                continue
            q1, q3 = finite.quantile(.25), finite.quantile(.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            if outlier_action == "Remove rows with numeric outliers":
                mask &= result[col].between(low, high) | result[col].isna()
            elif outlier_action == "Cap numeric outliers":
                result[col] = result[col].clip(low, high)
            else:
                raise ValueError("Unsupported outlier strategy.")
        if outlier_action == "Remove rows with numeric outliers":
            before = len(result)
            result = result.loc[mask].copy()
            notes.append(f"Removed {before-len(result)} rows outside numeric IQR bounds.")
        else:
            notes.append("Capped numeric values at IQR lower and upper bounds.")
    return result, notes


UNKNOWN_MARKERS = {"", "unknown", "n/a", "not specified", "unspecified", "null"}

def normalize_categorical_values(df, columns=None, normalize_case=False, unknown_as_missing=False):
    """Trim categorical strings and optionally normalize case/unknown markers."""
    result = df.copy(deep=True)
    selected = list(columns) if columns is not None else [
        c for c in result.columns
        if (pd.api.types.is_object_dtype(result[c]) or pd.api.types.is_string_dtype(result[c])
            or isinstance(result[c].dtype, pd.CategoricalDtype))
    ]
    role_profile = infer_column_roles(result)
    identifier_names = set(role_profile.loc[role_profile["Role"] == "Identifier", "Column"].tolist())
    notes = []
    for col in selected:
        if col not in result.columns:
            raise ValueError(f"Column not found: {col}")
        if str(col) in identifier_names:
            notes.append(f"{col}: skipped categorical normalization because it is an identifier.")
            continue
        values = result[col].astype("string").str.strip()
        if unknown_as_missing:
            values = values.mask(values.str.casefold().isin(UNKNOWN_MARKERS))
        if normalize_case:
            # Use the most common observed spelling as the canonical label.
            non_null = values.dropna()
            canonical = {}
            if not non_null.empty:
                frame = pd.DataFrame({"value": non_null, "key": non_null.str.casefold()})
                canonical = frame.groupby("key")["value"].agg(lambda x: x.value_counts().index[0]).to_dict()
            values = values.map(lambda v: canonical.get(v.casefold(), v) if pd.notna(v) else pd.NA)
        result[col] = values
        notes.append(f"{col}: trimmed categorical text" +
                     ("; normalized case" if normalize_case else "") +
                     ("; mapped unknown markers to missing" if unknown_as_missing else "") + ".")
    return result, notes

def handle_missing_values(df, numeric_strategy="Keep unchanged", categorical_strategy="Keep unchanged",
                          numeric_constant=None, categorical_constant="Unknown"):
    """Handle missing values with separate numeric and categorical policies."""
    result = df.copy(deep=True)
    notes = []
    if result.columns.duplicated().any():
        raise ValueError("Rename duplicate column headers before column-based missing-value handling.")
    role_profile = infer_column_roles(result)
    numeric_cols = role_profile.loc[role_profile["Role"] == "Numeric measure", "Column"].tolist()
    categorical_cols = role_profile.loc[role_profile["Role"].isin(
        ["Categorical", "Numeric category", "Boolean", "Date/Time"]), "Column"].tolist()
    excluded_ids = role_profile.loc[role_profile["Role"] == "Identifier", "Column"].tolist()
    if excluded_ids:
        notes.append("Identifier columns were excluded from automatic missing-value imputation: " + ", ".join(map(str, excluded_ids)) + ".")
    if numeric_strategy == "Auto (recommended)":
        numeric_strategy = "Median"
    if numeric_strategy == "Drop rows":
        before = len(result)
        result = result.dropna(subset=numeric_cols) if numeric_cols else result
        notes.append(f"Dropped {before-len(result)} rows with missing numeric values.")
    elif numeric_strategy in ("Mean", "Median", "Constant"):
        for col in numeric_cols:
            series = result[col].replace([np.inf, -np.inf], np.nan)
            if numeric_strategy == "Mean":
                fill = series.mean()
            elif numeric_strategy == "Median":
                fill = series.median()
            else:
                if numeric_constant is None or str(numeric_constant).strip() == "":
                    raise ValueError("Enter a numeric constant for numeric missing-value filling.")
                try:
                    fill = float(numeric_constant)
                except (TypeError, ValueError) as exc:
                    raise ValueError("Numeric fill constant must be a valid number.") from exc
            if pd.notna(fill):
                result[col] = series.fillna(fill)
        notes.append(f"Handled numeric missing values using {numeric_strategy.lower()}.")
    elif numeric_strategy != "Keep unchanged":
        raise ValueError("Unsupported numeric missing-value strategy.")

    if categorical_strategy == "Auto (recommended)":
        categorical_strategy = "Mode"
    if categorical_strategy == "Drop rows":
        before = len(result)
        result = result.dropna(subset=categorical_cols) if categorical_cols else result
        notes.append(f"Dropped {before-len(result)} rows with missing categorical values.")
    elif categorical_strategy in ("Mode", "Constant"):
        for col in categorical_cols:
            series = result[col]
            if categorical_strategy == "Mode":
                modes = series.mode(dropna=True)
                if modes.empty:
                    continue
                fill = modes.iloc[0]
            else:
                fill = categorical_constant
                if fill is None or str(fill) == "":
                    raise ValueError("Enter a categorical constant for categorical missing-value filling.")
            result[col] = series.astype("object").where(series.notna(), fill)
        notes.append(f"Handled categorical missing values using {categorical_strategy.lower()}.")
    elif categorical_strategy != "Keep unchanged":
        raise ValueError("Unsupported categorical missing-value strategy.")
    return result, notes
