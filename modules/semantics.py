"""Conservative semantic column-role detection for dynamic datasets."""
import re
import pandas as pd

ID_NAME = re.compile(r"(^id$|(^|[_\s-])id$|response.?id|record.?id|customer.?id|student.?id|employee.?id|uuid|guid)", re.I)
DATE_NAME = re.compile(r"(?:^|[_\\s-])(date|time|timestamp)(?:$|[_\\s-])|timestamp|created_at|updated_at|year_month", re.I)
CATEGORY_NAME = re.compile(r"(category|type|status|country|city|role|level|education|employment|industry|sentiment|trust|language|platform|framework|database|ide|size|group|rating|likert|satisfaction|(^|[_\\s-])sat($|[_\\s-]))", re.I)

def infer_column_roles(df):
    """Return a profile with role + reason. Names are hints, not ground truth."""
    rows = []
    for pos, col in enumerate(df.columns):
        s = df.iloc[:, pos]
        name = str(col)
        valid = s.dropna()
        unique = int(valid.nunique(dropna=True)) if len(valid) else 0
        ratio = unique / max(len(valid), 1)
        dtype = str(s.dtype)
        lower = name.casefold()

        if ID_NAME.search(name) or (len(valid) >= 20 and ratio >= 0.98 and unique == len(valid)):
            role, reason = "Identifier", "Column name or near-unique values indicate a record identifier."
        elif pd.api.types.is_datetime64_any_dtype(s) or DATE_NAME.search(name):
            role, reason = "Date/Time", "Datetime dtype or date/time-like column name."
        elif pd.api.types.is_bool_dtype(s):
            role, reason = "Boolean", "Boolean values detected."
        elif pd.api.types.is_numeric_dtype(s):
            if CATEGORY_NAME.search(name) or (unique <= 2 and len(valid) >= 20):
                role, reason = "Numeric category", "Numeric values appear to represent a small set of categories or coded labels."
            else:
                role, reason = "Numeric measure", "Numeric values suitable for statistical summaries, subject to domain validation."
        elif isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
            role, reason = "Categorical", "Text/category values."
        else:
            role, reason = "Other", "No reliable semantic role could be inferred."
        rows.append({"Column": name, "Role": role, "Dtype": dtype, "Non-missing": int(s.notna().sum()),
                     "Unique": unique, "Unique %": round(ratio * 100, 1), "Reason": reason})
    return pd.DataFrame(rows, columns=["Column", "Role", "Dtype", "Non-missing", "Unique", "Unique %", "Reason"])

def identifier_columns(df):
    profile = infer_column_roles(df)
    return profile.loc[profile["Role"] == "Identifier", "Column"].tolist()

def analysis_columns(df, include_identifiers=False):
    ids = set() if include_identifiers else set(identifier_columns(df))
    return [c for c in df.columns if c not in ids]
