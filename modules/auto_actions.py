"""Independent automatic actions for DataScope's four preparation workspaces."""
import pandas as pd
from modules.cleaning import clean_data, normalize_categorical_values, handle_missing_values
from modules.preprocessing import preprocess_data
from modules.semantics import infer_column_roles, identifier_columns


def auto_data_cleaning(df):
    """Conservative cleaning: exact duplicates, text normalization, and infinity review."""
    working = df.copy(deep=True)
    working, notes = clean_data(
        working,
        remove_duplicates=True,
        missing_action="Keep unchanged",
        outlier_action="Do nothing",
        normalize=False,
        infinity_action="Replace with missing",
    )
    working, text_notes = normalize_categorical_values(
        working, columns=None, normalize_case=True, unknown_as_missing=False
    )
    notes.extend(text_notes)
    notes.append("Auto cleaning did not delete or cap IQR outliers; they remain available for review.")
    return working, notes


def auto_handle_missing(df):
    """Median for numeric measures, mode for categorical-like columns; preserve IDs."""
    return handle_missing_values(
        df,
        numeric_strategy="Auto (recommended)",
        categorical_strategy="Auto (recommended)",
    )


def auto_encode_categorical(df, max_categories=30):
    """Multi-label one-hot or one-hot by semantic role; leave IDs/high-cardinality columns."""
    roles = infer_column_roles(df)
    id_cols = set(identifier_columns(df))
    categorical_cols = roles.loc[
        roles["Role"].isin(["Categorical", "Numeric category", "Boolean"]), "Column"
    ].tolist()
    categorical_cols = [c for c in categorical_cols if c not in id_cols]

    multi_cols, onehot_cols, skipped = [], [], []
    for col in categorical_cols:
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        if float(values.str.contains(";", regex=False).mean()) >= 0.20:
            multi_cols.append(col)
        elif int(values.nunique()) <= max_categories:
            onehot_cols.append(col)
        else:
            skipped.append(col)

    encoded = df.copy(deep=True)
    notes = []
    if id_cols:
        notes.append("Identifier columns excluded: " + ", ".join(map(str, sorted(id_cols))) + ".")
    if multi_cols:
        encoded, msg = preprocess_data(encoded, "Multi-Label One-Hot Encoding", multi_cols)
        notes.append(msg)
    if onehot_cols:
        encoded, msg = preprocess_data(encoded, "One-Hot Encoding", onehot_cols)
        notes.append(msg)
    if skipped:
        notes.append("High-cardinality columns left unchanged: " + ", ".join(map(str, skipped)) + ".")
    if not multi_cols and not onehot_cols:
        notes.append("No categorical columns met the safe automatic-encoding rules.")
    return encoded, notes


def auto_preprocess(df):
    """Impute selected numeric measures with median, then apply StandardScaler."""
    roles = infer_column_roles(df)
    numeric_cols = roles.loc[roles["Role"] == "Numeric measure", "Column"].tolist()
    if not numeric_cols:
        return df.copy(deep=True), ["No numeric measure columns found; scaling was skipped."]
    prepared = df.copy(deep=True)
    # Median imputation is local to this derived ML-ready copy, not the working dataset.
    prepared, missing_msg = preprocess_data(
        prepared, "Auto Handle Missing Values", list(prepared.columns)
    )
    scaled, scale_msg = preprocess_data(
        prepared, "StandardScaler", numeric_cols, missing_strategy="Median"
    )
    return scaled, [
        "Numeric missing values were handled automatically before scaling.",
        missing_msg,
        scale_msg,
        "Identifier and numeric-category columns were excluded from automatic scaling.",
    ]
