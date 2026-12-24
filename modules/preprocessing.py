"""Copy-safe preprocessing with explicit missing/infinity handling."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from modules.semantics import infer_column_roles


def preprocess_data(df, method, columns, fill_constant=None, missing_strategy="Median", infinity_strategy="Replace with missing"):
    if not columns:
        raise ValueError("Select at least one column.")
    if df.columns.duplicated().any():
        raise ValueError("Rename duplicate column headers before preprocessing to avoid ambiguous column selection.")
    if len(set(columns)) != len(columns):
        raise ValueError("Selected columns must be unique.")
    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Unknown columns: {missing_cols}")
    result = df.copy(deep=True)
    if method == "Auto Handle Missing Values":
        roles = infer_column_roles(result).set_index("Column")["Role"].to_dict()
        skipped_ids = []
        for col in columns:
            series = result[col]
            role = roles.get(str(col), "Other")
            if role == "Identifier":
                skipped_ids.append(str(col))
                continue
            if role == "Numeric measure":
                finite = series.replace([np.inf, -np.inf], np.nan)
                fill = finite.median()
                if pd.notna(fill):
                    result[col] = finite.fillna(fill)
            else:
                modes = series.mode(dropna=True)
                if not modes.empty:
                    result[col] = series.astype("object").where(series.notna(), modes.iloc[0])
        message = "Automatic missing-value handling completed: numeric measures used median; categorical/boolean/date-like fields used mode. All-null columns were left unchanged."
        if skipped_ids:
            message += " Identifier columns were left unchanged: " + ", ".join(skipped_ids) + "."
        return result, message
    if method == "Drop missing rows":
        return result.dropna(subset=columns), "Rows containing missing values in selected columns were removed."
    if method.startswith("Fill missing"):
        for col in columns:
            series = result[col]
            if method.endswith("mode"):
                modes = series.mode(dropna=True)
                if not modes.empty:
                    result[col] = series.fillna(modes.iloc[0])
                else:
                    raise ValueError(f"Column '{col}' has no non-missing mode; choose constant filling instead.")
            elif method.endswith("constant"):
                value = fill_constant
                if value is None:
                    raise ValueError("Enter a constant replacement value.")
                if pd.api.types.is_numeric_dtype(series):
                    try: value = pd.to_numeric(value)
                    except (ValueError, TypeError) as exc: raise ValueError(f"Constant for {col} must be numeric.") from exc
                result[col] = series.fillna(value)
            elif pd.api.types.is_numeric_dtype(series):
                finite = series.replace([np.inf, -np.inf], np.nan).dropna()
                if finite.empty:
                    raise ValueError(f"Column '{col}' has no finite values; use constant or mode filling.")
                value = finite.mean() if method.endswith("mean") else finite.median()
                result[col] = series.replace([np.inf, -np.inf], np.nan).fillna(value)
            elif series.isna().all():
                raise ValueError(f"Column '{col}' has no finite values; use constant or mode filling.")
            else:
                raise ValueError(f"Mean and median require numeric column '{col}'.")
        return result, "Missing values handled using the selected strategy."
    if method == "Label Encoding":
        for col in columns:
            series = result[col]
            sentinel = "__DATASCOPE_MISSING__"
            while sentinel in set(series.dropna().astype(str)):
                sentinel += "_"
            values = series.astype("string").fillna(sentinel).astype(str)
            result[col] = LabelEncoder().fit_transform(values)
        return result, "Label encoding completed; missing values use a collision-safe internal category."
    if method == "One-Hot Encoding":
        # One-hot encoding is intended for one category per row.
        encoded = result.copy(deep=True)
        for col in columns:
            encoded[col] = encoded[col].astype("object")
            sentinel = "__DATASCOPE_MISSING__"
            existing = set(encoded[col].dropna().astype(str))
            while sentinel in existing:
                sentinel += "_"
            if encoded[col].isna().any():
                encoded[col] = encoded[col].where(encoded[col].notna(), sentinel)
        return pd.get_dummies(encoded, columns=columns, dummy_na=False, dtype=int), "One-hot encoding completed."

    if method == "Multi-Label One-Hot Encoding":
        # For survey columns containing several selections separated by semicolons.
        encoded = result.drop(columns=columns).copy(deep=True)
        generated = {}
        existing_names = set(encoded.columns)
        for col in columns:
            series = result[col].astype("string")
            tokens = series.fillna("").str.split(";").apply(
                lambda items: sorted({item.strip() for item in items if item and item.strip()})
            )
            all_labels = sorted({label for items in tokens for label in items})
            for label in all_labels:
                safe_label = str(label).replace(" ", "_")[:80]
                new_name = f"{col}__{safe_label}"
                if new_name in existing_names or new_name in generated:
                    raise ValueError(f"Generated multi-label column name already exists: {new_name}")
                generated[new_name] = tokens.map(lambda items, value=label: int(value in items)).astype("int8")
        if generated:
            features = pd.DataFrame(generated, index=result.index)
            encoded = pd.concat([encoded, features], axis=1)
        return encoded, "Multi-label one-hot encoding completed; semicolon-separated selections became binary indicator columns."
    if method in ("StandardScaler", "MinMaxScaler"):
        for col in columns:
            if not pd.api.types.is_numeric_dtype(result[col]):
                raise ValueError(f"Scaling can only be applied to numeric column '{col}'.")
            finite = result[col].replace([np.inf, -np.inf], np.nan)
            if finite.isna().any():
                if infinity_strategy == "Reject":
                    raise ValueError(f"Column '{col}' contains missing or infinite values.")
                if missing_strategy == "Drop rows":
                    result = result.loc[finite.notna()].copy()
                elif missing_strategy == "Mean":
                    fill = finite.mean()
                    if pd.isna(fill): raise ValueError(f"Column '{col}' has no finite values to impute.")
                    result[col] = finite.fillna(fill)
                elif missing_strategy == "Median":
                    fill = finite.median()
                    if pd.isna(fill): raise ValueError(f"Column '{col}' has no finite values to impute.")
                    result[col] = finite.fillna(fill)
                elif missing_strategy == "Constant":
                    if fill_constant is None: raise ValueError("Enter a constant replacement value.")
                    result[col] = finite.fillna(float(fill_constant))
                else:
                    raise ValueError("Unsupported scaling missing-value strategy.")
            else:
                result[col] = finite
        scaler = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
        # Scalers return floating-point arrays; cast explicitly to avoid incompatible
        # assignments into nullable integer columns (pandas FutureWarning).
        scaled_values = scaler.fit_transform(result[columns].astype("float64"))
        result[columns] = scaled_values
        return result, f"{method} completed. Missing/infinite handling: {missing_strategy}."
    raise ValueError("Unknown preprocessing operation.")
