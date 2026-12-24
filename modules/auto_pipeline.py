"""Conservative end-to-end automatic data preparation pipeline."""
import pandas as pd
from modules.cleaning import clean_data, handle_missing_values, normalize_categorical_values
from modules.preprocessing import preprocess_data
from modules.semantics import infer_column_roles, identifier_columns


def run_auto_all_pipeline(source_df):
    """Return (cleaned_data, encoded_data, notes) without mutating source_df."""
    if source_df.columns.duplicated().any():
        raise ValueError("Rename duplicate column headers before running Auto for All.")

    working = source_df.copy(deep=True)
    notes = []

    working, clean_notes = clean_data(
        working,
        remove_duplicates=True,
        missing_action="Keep unchanged",
        outlier_action="Do nothing",
        normalize=False,
        infinity_action="Replace with missing",
    )
    notes.extend(clean_notes)

    working, category_notes = normalize_categorical_values(
        working,
        columns=None,
        normalize_case=True,
        unknown_as_missing=True,
    )
    notes.extend(category_notes)

    working, missing_notes = handle_missing_values(
        working,
        numeric_strategy="Auto (recommended)",
        categorical_strategy="Auto (recommended)",
    )
    notes.extend(missing_notes)

    # Encoded features are stored separately; the readable cleaned dataset remains intact.
    encoded = working.copy(deep=True)
    roles = infer_column_roles(working)
    id_cols = set(identifier_columns(working))
    categorical_cols = roles.loc[
        roles["Role"].isin(["Categorical", "Numeric category", "Boolean"]), "Column"
    ].tolist()
    categorical_cols = [col for col in categorical_cols if col not in id_cols]
    if id_cols:
        notes.append(
            "Identifier columns were excluded from automatic categorical encoding: "
            + ", ".join(map(str, sorted(id_cols))) + "."
        )

    multi_label_cols, one_hot_cols, skipped_high_cardinality = [], [], []
    for col in categorical_cols:
        values = working[col].dropna().astype(str)
        if values.empty:
            continue
        multi_ratio = float(values.str.contains(";", regex=False).mean())
        unique_count = int(values.nunique())
        if multi_ratio >= 0.20:
            multi_label_cols.append(col)
        elif unique_count <= 30:
            one_hot_cols.append(col)
        else:
            skipped_high_cardinality.append(col)

    if multi_label_cols:
        encoded, message = preprocess_data(encoded, "Multi-Label One-Hot Encoding", multi_label_cols)
        notes.append(message)
    if one_hot_cols:
        encoded, message = preprocess_data(encoded, "One-Hot Encoding", one_hot_cols)
        notes.append(message)
    if skipped_high_cardinality:
        notes.append(
            "High-cardinality categorical columns were left unchanged to avoid creating too many "
            "features: " + ", ".join(map(str, skipped_high_cardinality)) + "."
        )

    notes.append(
        "Automatic scaling was not applied. Select StandardScaler or MinMaxScaler based on the "
        "machine-learning model and workflow."
    )
    return working, encoded, notes
