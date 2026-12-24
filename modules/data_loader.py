"""Dataset loading, validation and conservative type inference."""
from io import BytesIO
import pandas as pd

MAX_UPLOAD_MB = 200


def sheet_names(uploaded_file):
    uploaded_file.seek(0)
    try:
        names = pd.ExcelFile(uploaded_file).sheet_names
    except Exception as exc:
        raise ValueError("The Excel file is invalid, damaged, or uses an unsupported format.") from exc
    finally:
        uploaded_file.seek(0)
    return names


def detect_types(df, numeric_threshold=.95, datetime_threshold=.90):
    result, notes = df.copy(), []
    for pos in range(result.shape[1]):
        series = result.iloc[:, pos]
        col = result.columns[pos]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        if str(col).lower().endswith("id"):
            continue
        valid = series.dropna()
        if valid.empty:
            continue
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            bool_map = {"true": True, "false": False, "yes": True, "no": False, "y": True, "n": False}
            normalized = valid.astype(str).str.strip().str.casefold()
            if len(normalized) and normalized.isin(bool_map).all() and normalized.nunique() <= 2:
                result.isetitem(pos, series.map(lambda value: bool_map.get(str(value).strip().casefold()) if pd.notna(value) else pd.NA).astype("boolean"))
                notes.append(f"{col}: detected boolean data.")
                continue
        numeric_source = series.astype("string").str.strip() if (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)) else series
        converted = pd.to_numeric(numeric_source, errors="coerce")
        if converted.notna().sum() / len(valid) >= numeric_threshold:
            lost = int(len(valid) - converted.notna().sum())
            result.isetitem(pos, converted)
            notes.append(f"{col}: detected numeric ({lost} invalid values became missing).")
            continue
        # Only attempt date inference when values contain date-like separators or month names.
        sample = valid.astype(str).head(100)
        date_like = sample.str.contains(r"[-/:]|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", case=False, regex=True).mean()
        if date_like >= .6:
            try:
                dates = pd.to_datetime(series, errors="coerce", format="mixed")
                if dates.notna().sum() / len(valid) >= datetime_threshold:
                    result.isetitem(pos, dates)
                    notes.append(f"{col}: detected date/time.")
                    continue
            except (ValueError, TypeError, OverflowError):
                pass
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            unique_ratio = valid.nunique(dropna=True) / len(valid)
            if unique_ratio <= .8:
                result.isetitem(pos, series.astype("category"))
                notes.append(f"{col}: detected categorical data.")
    return result, notes


def load_data(uploaded_file, sheet=0, max_size_mb=MAX_UPLOAD_MB):
    name = str(getattr(uploaded_file, "name", "")).lower()
    try:
        uploaded_file.seek(0)
        data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        if len(data) > max_size_mb * 1024 * 1024:
            raise ValueError(f"File exceeds the configured upload limit of {max_size_mb} MB.")
        if name.endswith(".csv"):
            last_error = None
            for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(BytesIO(data), encoding=encoding, low_memory=False)
                    break
                except UnicodeDecodeError as exc:
                    last_error = exc
            else:
                raise ValueError("CSV text encoding is not supported. Save the file as UTF-8 and try again.") from last_error
        elif name.endswith(".xlsx"):
            df = pd.read_excel(BytesIO(data), sheet_name=sheet, engine="openpyxl")
        elif name.endswith(".xls"):
            df = pd.read_excel(BytesIO(data), sheet_name=sheet, engine="xlrd")
        else:
            raise ValueError("Unsupported file format. Upload a CSV, XLSX, or XLS file.")
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty and contains no header or records.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("The CSV structure is invalid. Check delimiters and quoted values.") from exc
    except ImportError as exc:
        raise ValueError("The required Excel reader is unavailable. Install the dependencies from requirements.txt.") from exc
    except (OSError, ValueError):
        raise
    except Exception as exc:
        raise ValueError("Could not read the dataset. Check that the file is valid and not password-protected.") from exc
    if df.empty and len(df.columns) == 0:
        raise ValueError("The uploaded dataset is empty and has no columns.")
    return df


def profile_data(df):
    return pd.DataFrame({"Column": [str(c) for c in df.columns], "Type": df.dtypes.astype(str).values,
                         "Missing": df.isna().sum().values,
                         "Missing %": (df.isna().mean() * 100).round(1).values,
                         "Unique": [df.iloc[:, i].nunique(dropna=True) for i in range(df.shape[1])]})


def load_data_dictionary(uploaded_file):
    """Read a conventional Data Dictionary sheet when present in an Excel workbook."""
    try:
        uploaded_file.seek(0)
        payload = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        workbook = pd.ExcelFile(BytesIO(payload))
        candidates = [name for name in workbook.sheet_names if str(name).strip().casefold() in
                      {"data dictionary", "data description", "dictionary", "metadata"}]
        if not candidates:
            return pd.DataFrame()
        return pd.read_excel(BytesIO(payload), sheet_name=candidates[0])
    except Exception:
        return pd.DataFrame()
    finally:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
