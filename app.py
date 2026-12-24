import streamlit as st
import pandas as pd
from modules.data_loader import load_data, profile_data, sheet_names, detect_types, load_data_dictionary
from modules.cleaning import clean_data, convert_type
from modules.analysis import get_summary, get_group_analysis, get_correlation, get_relationship, get_observations
from modules.visualization import make_chart
from modules.preprocessing import preprocess_data
from modules.export import make_csv, make_excel, make_report, make_pdf_report
from modules.quality import quality_report
from modules.cleaning import infinity_profile, handle_missing_values, normalize_categorical_values
from modules.semantics import infer_column_roles, identifier_columns
from modules.auto_pipeline import run_auto_all_pipeline
from modules.auto_actions import auto_data_cleaning, auto_handle_missing, auto_encode_categorical, auto_preprocess



def display_dataframe(frame, **kwargs):
    """Display a safe copy; never changes the working dataset."""
    safe = frame.copy(deep=True)
    for pos, col in enumerate(safe.columns):
        series = safe.iloc[:, pos]
        if isinstance(series.dtype, pd.CategoricalDtype):
            safe.isetitem(pos, series.astype("string"))
        elif pd.api.types.is_object_dtype(series.dtype):
            non_missing = series.dropna()
            if not non_missing.empty and non_missing.map(type).nunique() > 1:
                safe.isetitem(pos, series.map(lambda v: pd.NA if pd.isna(v) else str(v)).astype("string"))
    st.dataframe(safe, **kwargs)


st.set_page_config(page_title="DataScope Studio", page_icon="◈", layout="wide")
st.markdown("""<style>
.stApp {background:#0b1020;color:#e8edf7}
section[data-testid="stSidebar"] {background:#111a2e}
.block-container {padding-top:1.5rem;max-width:1500px}
[data-testid="stMetric"] {background:#151f35;padding:16px;border:1px solid #263653;border-radius:14px}
div.stButton>button {border-radius:10px;font-weight:600}
h1,h2,h3 {letter-spacing:-.4px}
.small-muted {color:#91a1bd}
</style>""", unsafe_allow_html=True)

st.sidebar.markdown("# ◈ DataScope")
st.sidebar.caption("DATA ANALYSIS STUDIO")
page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "Handling Missing Data",
        "Handling Categorical Data",
        "Data Preprocessing",
        "EDA & Insights",
        "Visualization",
        "Export Center",
        "✦ Bonus Lab",
    ],
)
st.sidebar.divider()
uploaded = st.sidebar.file_uploader("Upload dataset", type=["csv","xlsx","xls"])
if uploaded is not None:
    try:
        max_upload_mb = int(st.get_option("server.maxUploadSize"))
        if uploaded.size > max_upload_mb * 1024 * 1024:
            raise ValueError(f"File exceeds the configured {max_upload_mb} MB upload limit.")
        sheet=0
        if uploaded.name.lower().endswith((".xlsx",".xls")):
            sheet=st.sidebar.selectbox("Excel sheet",sheet_names(uploaded))
        key=(uploaded.file_id,sheet)
        if st.session_state.get("file_key")!=key:
            raw=load_data(uploaded,sheet)
            st.session_state["data_dictionary"] = load_data_dictionary(uploaded) if uploaded.name.lower().endswith((".xlsx", ".xls")) else pd.DataFrame()
            st.session_state["raw_data"]=raw
            st.session_state["data"],st.session_state["type_notes"]=detect_types(raw)
            st.session_state["file_name"]=uploaded.name
            st.session_state["file_key"]=key
            st.session_state["cleaning_history"]=[]
            st.session_state["preprocessing_history"]=[]
            st.session_state["group_results"]=[]
            st.session_state["visualization_summaries"]=[]
            st.session_state.pop("processed_data",None)
            st.session_state.pop("last_chart",None)
    except Exception as e:
        # Never leave a previous dataset active after a failed replacement upload.
        for state_key in (
            "raw_data", "data", "type_notes", "data_dictionary", "file_name", "file_key",
            "processed_data", "last_chart", "cleaning_history",
            "preprocessing_history", "group_results", "visualization_summaries",
        ):
            st.session_state.pop(state_key, None)
        st.sidebar.error(f"Could not read file: {e}")

if "data" not in st.session_state:
    st.title("◈ DataScope Studio")
    st.subheader("Turn raw data into clear decisions.")
    st.info("Upload a CSV or Excel file from the left sidebar to start. The application works with different datasets.")
    st.markdown("### Your workflow")
    c1,c2,c3,c4 = st.columns(4)
    for col, n, t in zip([c1,c2,c3,c4],["01","02","03","04"],["Explore","Clean","Understand","Export"]):
        col.metric(n,t)
    st.stop()

data = st.session_state["data"]
raw = st.session_state["raw_data"]
st.sidebar.caption(f"Loaded: {st.session_state.get('file_name','dataset')}")
st.sidebar.caption(f"{len(data):,} rows × {len(data.columns)} columns")
if st.sidebar.button("↶ Reset to original dataset", use_container_width=True):
    st.session_state["data"] = st.session_state["raw_data"].copy(deep=True)
    st.session_state.pop("processed_data", None)
    st.session_state.pop("last_chart", None)
    st.session_state["cleaning_history"] = []
    st.session_state["preprocessing_history"] = []
    st.session_state["group_results"] = []
    st.session_state["visualization_summaries"] = []
    st.sidebar.success("Original uploaded dataset restored.")
    st.rerun()

if data.empty or data.shape[1] == 0:
    st.warning("This file contains column headers but no data rows (or no usable columns). Upload a dataset with at least one row to use analysis tools. The reset control remains available in the sidebar.")
    st.stop()

# Global automatic workflow button — available regardless of the selected workspace page.
with st.sidebar:
    st.divider()
    if st.button("⚡ AUTO ALL", type="primary", use_container_width=True):
        try:
            cleaned, encoded, auto_notes = run_auto_all_pipeline(data)
            roles_after_encoding = infer_column_roles(encoded)
            numeric_for_scaling = roles_after_encoding.loc[
                roles_after_encoding["Role"] == "Numeric measure", "Column"
            ].tolist()
            if numeric_for_scaling:
                encoded, scaling_message = preprocess_data(
                    encoded, "StandardScaler", numeric_for_scaling, missing_strategy="Median"
                )
                auto_notes.append("StandardScaler applied to detected numeric measures in the ML-ready copy.")
            else:
                auto_notes.append("No numeric measure columns available for automatic scaling.")
            st.session_state["data"] = cleaned
            st.session_state["processed_data"] = encoded
            st.session_state.setdefault("cleaning_history", []).extend(auto_notes)
            st.session_state.setdefault("preprocessing_history", []).append(
                "AUTO ALL: cleaning + missing data + categorical encoding + numeric scaling."
            )
            st.session_state.pop("last_chart", None)
            st.sidebar.success("AUTO ALL completed.")
            st.session_state["auto_all_notes"] = auto_notes
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"AUTO ALL failed: {exc}")

if page == "Dashboard":
    st.title("Good data starts with a clear overview.")
    st.caption("WORKSPACE / DASHBOARD")
    profile = profile_data(data)
    a,b,c,d = st.columns(4)
    a.metric("Records", f"{len(data):,}")
    b.metric("Variables", len(data.columns))
    c.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    d.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    st.markdown("### Dataset snapshot")
    left,right = st.columns([1.3,1])
    with left:
        display_dataframe(data.head(8), width="stretch")
    with right:
        st.markdown("#### Column composition")
        display_dataframe(profile[["Column","Type","Missing","Unique"]], width="stretch", hide_index=True)
    st.markdown("### Automatic column understanding")
    display_dataframe(infer_column_roles(data), width="stretch", hide_index=True)
    st.markdown("### Quick signals")
    st.write("Categorical / other fields:", ", ".join(map(str,data.select_dtypes(exclude="number").columns)) or "None")
    for note in st.session_state.get("type_notes",[]): st.caption(note)
    ncols=data.select_dtypes(include="number").columns.tolist()
    if ncols:
        st.write("Numeric fields detected:", ", ".join(ncols))
    else:
        st.info("No numeric columns detected yet. Use Data Explorer to review inferred types.")

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.caption("Inspect the dataset before changing it.")
    st.metric("Dataset shape", f"{data.shape[0]:,} rows × {data.shape[1]} columns")
    tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs(["Preview","Structure","Statistics","First & last rows","Semantic roles","Data Dictionary"])
    with tab1: display_dataframe(data, width="stretch", height=420)
    with tab2: display_dataframe(profile_data(data), width="stretch", hide_index=True)
    with tab3: display_dataframe(data.describe(include="all").T, width="stretch")
    with tab4:
        x,y=st.columns(2)
        x.markdown("**First 10 rows**"); display_dataframe(data.head(10),width="stretch")
        y.markdown("**Last 10 rows**"); display_dataframe(data.tail(10),width="stretch")
    with tab5: display_dataframe(infer_column_roles(data), width="stretch", hide_index=True)
    with tab6:
        dictionary = st.session_state.get("data_dictionary", pd.DataFrame())
        if not dictionary.empty:
            display_dataframe(dictionary, width="stretch", hide_index=True)
        else:
            st.info("No Data Dictionary sheet was found in this workbook. Column roles are inferred conservatively from names, types and values.")

elif page == "Data Cleaning":
    st.title("Data Cleaning")
    st.caption("Clean duplicated rows, inconsistent text, data types, infinite values and review outliers.")

    quality = quality_report(data)
    m1, m2, m3 = st.columns(3)
    m1.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    m2.metric("Exact duplicate rows", f"{int(data.duplicated().sum()):,}")
    outlier_total = int(quality["outlier_report"]["Outliers"].sum()) if not quality["outlier_report"].empty else 0
    m3.metric("IQR outliers flagged", f"{outlier_total:,}")

    st.markdown("### Automatic cleaning")
    st.caption("Auto removes exact duplicate rows, normalizes categorical text and converts infinite values to missing. It does not silently delete statistical outliers.")
    if st.button("⚡ Auto Clean Data", type="primary", key="auto_clean_data"):
        try:
            cleaned, notes = auto_data_cleaning(data)
            st.session_state["data"] = cleaned
            st.session_state.pop("processed_data", None)
            st.session_state.setdefault("cleaning_history", []).extend(notes)
            st.session_state.pop("last_chart", None)
            st.success(f"Automatic cleaning completed: {len(data) - len(cleaned):,} duplicate rows removed.")
            for note in notes:
                st.write("•", note)
            data = cleaned
        except Exception as exc:
            st.error(f"Automatic cleaning failed: {exc}")

    with st.expander("Data quality review", expanded=True):
        st.markdown("**Missing values by column**")
        display_dataframe(
            data.isna().sum().rename("Missing").to_frame().assign(
                **{"Missing %": (data.isna().mean() * 100).round(2)}
            ), width="stretch"
        )
        if not quality["domain_anomaly_report"].empty:
            st.markdown("**Domain-specific anomaly review**")
            display_dataframe(quality["domain_anomaly_report"], width="stretch", hide_index=True)
        if not quality["outlier_report"].empty:
            st.markdown("**IQR outlier review**")
            display_dataframe(quality["outlier_report"], width="stretch", hide_index=True)
            st.caption("IQR identifies statistical extremes. Review them before removing or capping values.")

    st.markdown("### Manual cleaning operations")
    with st.form("manual_clean_form"):
        c1, c2 = st.columns(2)
        with c1:
            remove_dupes = st.checkbox("Remove exact duplicate rows", value=False)
            normalize_spaces = st.checkbox("Trim leading/trailing spaces", value=True)
            normalize_case = st.checkbox("Normalize categorical letter case", value=False)
        with c2:
            outlier_action = st.selectbox(
                "IQR outlier treatment",
                ["Do nothing", "Remove rows with numeric outliers", "Cap numeric outliers"],
            )
            infinity_action = st.selectbox(
                "Infinite values",
                ["Keep unchanged", "Replace with missing", "Remove affected rows"],
            )
        clean_submit = st.form_submit_button("Apply selected cleaning", type="primary")

    if clean_submit:
        try:
            working = data.copy(deep=True)
            notes = []
            if normalize_spaces or normalize_case:
                working, text_notes = normalize_categorical_values(
                    working, columns=None, normalize_case=normalize_case, unknown_as_missing=False
                )
                notes.extend(text_notes)
            working, clean_notes = clean_data(
                working, remove_duplicates=remove_dupes, missing_action="Keep unchanged",
                outlier_action=outlier_action, normalize=False, infinity_action=infinity_action
            )
            notes.extend(clean_notes)
            st.session_state["data"] = working
            st.session_state.pop("processed_data", None)
            st.session_state.setdefault("cleaning_history", []).extend(notes)
            st.session_state.pop("last_chart", None)
            st.success("Selected cleaning operations applied.")
            for note in notes:
                st.write("•", note)
            data = working
        except Exception as exc:
            st.error(f"Cleaning failed: {exc}")

    st.markdown("### Convert column type")
    type_cols = [c for c in data.columns if c not in set(identifier_columns(data))]
    if type_cols:
        c1, c2 = st.columns(2)
        convert_col = c1.selectbox("Column", type_cols, key="clean_convert_column")
        convert_target = c2.selectbox(
            "New type", ["Numeric", "Date/Time", "Category", "Text"], key="clean_convert_target"
        )
        if st.button("Convert type", key="clean_convert_button"):
            try:
                converted, lost = convert_type(data, convert_col, convert_target)
                st.session_state["data"] = converted
                st.session_state.pop("processed_data", None)
                st.session_state.pop("last_chart", None)
                st.success(f"Converted {convert_col}. Invalid values set to missing: {lost}")
                data = converted
            except Exception as exc:
                st.error(f"Type conversion failed: {exc}")

    st.markdown("### Infinite values")
    st.write(infinity_profile(data) or "No infinite numeric values detected.")


elif page == "Handling Missing Data":
    st.title("Handling Missing Data")
    st.caption("Inspect and handle missing values independently for numeric and categorical columns.")

    missing_table = data.isna().sum().rename("Missing").to_frame()
    missing_table["Missing %"] = (data.isna().mean() * 100).round(2)
    missing_table = missing_table[missing_table["Missing"] > 0].sort_values("Missing", ascending=False)
    if missing_table.empty:
        st.success("No missing values detected in the current working dataset.")
    else:
        st.markdown("### Missing values overview")
        display_dataframe(missing_table, width="stretch")

    roles = infer_column_roles(data)
    numeric_cols = roles.loc[roles["Role"] == "Numeric measure", "Column"].tolist()
    categorical_cols = roles.loc[
        roles["Role"].isin(["Categorical", "Numeric category", "Boolean", "Date/Time"]), "Column"
    ].tolist()
    id_cols = identifier_columns(data)
    st.caption("Identifier columns are preserved and excluded from automatic imputation: " +
               (", ".join(map(str, id_cols)) if id_cols else "none detected") + ".")

    st.markdown("### Automatic missing-data handling")
    st.caption("Auto uses Median for numeric measures and Mode for categorical-like columns. All-null columns remain unchanged.")
    if st.button("⚡ Auto Handle Missing Data", type="primary", key="auto_missing_data"):
        try:
            result, notes = auto_handle_missing(data)
            st.session_state["data"] = result
            st.session_state.pop("processed_data", None)
            st.session_state.setdefault("cleaning_history", []).extend(notes)
            st.success(f"Auto missing-data handling completed. Remaining missing cells: {int(result.isna().sum().sum()):,}.")
            for note in notes:
                st.write("•", note)
            data = result
        except Exception as exc:
            st.error(f"Automatic missing-data handling failed: {exc}")

    st.markdown("### Manual missing-data strategies")
    with st.form("manual_missing_form"):
        c1, c2 = st.columns(2)
        with c1:
            numeric_strategy = st.selectbox(
                "Numeric columns",
                ["Keep unchanged", "Median", "Mean", "Constant", "Drop rows"],
            )
            numeric_constant = st.text_input("Numeric constant", value="")
        with c2:
            categorical_strategy = st.selectbox(
                "Categorical columns",
                ["Keep unchanged", "Mode", "Constant", "Drop rows"],
            )
            categorical_constant = st.text_input("Categorical constant", value="Unknown")
        missing_submit = st.form_submit_button("Apply missing-data strategies", type="primary")
    if missing_submit:
        try:
            result, notes = handle_missing_values(
                data, numeric_strategy=numeric_strategy, categorical_strategy=categorical_strategy,
                numeric_constant=numeric_constant, categorical_constant=categorical_constant
            )
            st.session_state["data"] = result
            st.session_state.pop("processed_data", None)
            st.session_state.setdefault("cleaning_history", []).extend(notes)
            st.success("Missing-data strategies applied.")
            for note in notes:
                st.write("•", note)
            data = result
        except Exception as exc:
            st.error(f"Missing-data handling failed: {exc}")


elif page == "Handling Categorical Data":
    st.title("Handling Categorical Data")
    st.caption("Inspect categorical variables and encode them using Label Encoding or One-Hot Encoding.")

    roles = infer_column_roles(data)
    categorical_cols = roles.loc[
        roles["Role"].isin(["Categorical", "Numeric category", "Boolean"]), "Column"
    ].tolist()
    id_cols = set(identifier_columns(data))
    eligible_cols = [c for c in categorical_cols if c not in id_cols]

    st.markdown("### Automatic categorical handling")
    st.caption("Auto uses Multi-Label One-Hot for semicolon-separated selections, One-Hot for low-cardinality categories, and leaves high-cardinality text and identifiers unchanged.")
    if st.button("⚡ Auto Handle Categorical Data", type="primary", key="auto_categorical"):
        try:
            encoded, notes = auto_encode_categorical(data)
            st.session_state["processed_data"] = encoded
            st.session_state.setdefault("preprocessing_history", []).append(
                "Automatic categorical encoding: " + "; ".join(notes)
            )
            st.success(f"Automatic categorical handling completed: {len(data.columns)} → {len(encoded.columns)} columns.")
            for note in notes:
                st.write("•", note)
            display_dataframe(encoded.head(20), width="stretch")
        except Exception as exc:
            st.error(f"Automatic categorical handling failed: {exc}")

    st.markdown("### Categorical column profile")
    if eligible_cols:
        display_dataframe(roles[roles["Column"].isin(eligible_cols)], width="stretch", hide_index=True)
        selected_cat = st.selectbox("Inspect category distribution", eligible_cols, key="cat_distribution_column")
        display_dataframe(
            data[selected_cat].value_counts(dropna=False).head(30).rename_axis("Value").reset_index(name="Count"),
            width="stretch", hide_index=True
        )
        st.markdown("### Manual encoding")
        with st.form("manual_categorical_form"):
            encoding_method = st.selectbox(
                "Encoding method", ["Label Encoding", "One-Hot Encoding", "Multi-Label One-Hot Encoding"]
            )
            encoding_cols = st.multiselect("Categorical columns", eligible_cols, default=[])
            encoding_submit = st.form_submit_button("Apply encoding", type="primary")
        if encoding_submit:
            try:
                encoded, message = preprocess_data(data, encoding_method, encoding_cols)
                st.session_state["processed_data"] = encoded
                st.session_state.setdefault("preprocessing_history", []).append(
                    f"{encoding_method}: {encoding_cols}; {message}"
                )
                st.success(message)
                display_dataframe(encoded.head(20), width="stretch")
            except Exception as exc:
                st.error(f"Categorical encoding failed: {exc}")
    else:
        st.info("No eligible categorical columns were detected. Identifier columns are intentionally excluded.")

    if "processed_data" in st.session_state:
        st.markdown("### Encoded dataset")
        display_dataframe(st.session_state["processed_data"].head(20), width="stretch")
        st.download_button(
            "Download encoded CSV", make_csv(st.session_state["processed_data"]),
            "datascope_categorical_encoded.csv", "text/csv", key="download_encoded_categories"
        )


elif page == "Data Preprocessing":
    st.title("Data Preprocessing")
    st.caption("Prepare numerical features for machine learning with StandardScaler and MinMaxScaler.")

    roles = infer_column_roles(data)
    numeric_cols = roles.loc[roles["Role"] == "Numeric measure", "Column"].tolist()
    id_cols = identifier_columns(data)
    st.caption("Identifier and numeric-category columns are excluded from automatic scaling.")

    st.markdown("### Automatic preprocessing")
    st.caption("Auto handles missing values in the derived preprocessing copy and applies StandardScaler to numeric measures. The working dataset remains unchanged.")
    if st.button("⚡ Auto Preprocess Data", type="primary", key="auto_preprocessing"):
        try:
            result, notes = auto_preprocess(data)
            st.session_state["processed_data"] = result
            st.session_state.setdefault("preprocessing_history", []).append(
                "Automatic preprocessing: " + "; ".join(notes)
            )
            st.success("Automatic preprocessing completed.")
            for note in notes:
                st.write("•", note)
            display_dataframe(result.head(20), width="stretch")
        except Exception as exc:
            st.error(f"Automatic preprocessing failed: {exc}")

    st.markdown("### Manual preprocessing")
    if numeric_cols:
        with st.form("manual_preprocessing_form"):
            method = st.selectbox("Scaling method", ["StandardScaler", "MinMaxScaler"])
            selected_cols = st.multiselect(
                "Numeric measure columns", numeric_cols, default=[],
                help="Identifier and numeric-category columns are excluded."
            )
            missing_strategy = st.selectbox(
                "Missing/infinite values before scaling", ["Median", "Mean", "Constant", "Drop rows", "Reject"]
            )
            constant = st.text_input("Constant value (if selected)", value="")
            submitted = st.form_submit_button("Apply preprocessing", type="primary")
        if submitted:
            try:
                result, message = preprocess_data(
                    data, method, selected_cols,
                    fill_constant=constant if constant.strip() else None,
                    missing_strategy=missing_strategy,
                )
                st.session_state["processed_data"] = result
                st.session_state.setdefault("preprocessing_history", []).append(
                    f"{method}: {selected_cols}; {message}"
                )
                st.success(message)
                display_dataframe(result.head(20), width="stretch")
            except Exception as exc:
                st.error(f"Preprocessing failed: {exc}")
    else:
        st.info("No numeric measure columns were detected.")

    if "processed_data" in st.session_state:
        st.markdown("### Current preprocessed / ML-ready dataset")
        processed = st.session_state["processed_data"]
        st.caption(f"{len(processed):,} rows × {len(processed.columns):,} columns")
        display_dataframe(processed.head(20), width="stretch")
        st.download_button(
            "Download preprocessed CSV", make_csv(processed),
            "datascope_preprocessed.csv", "text/csv", key="download_preprocessed_page"
        )


elif page == "EDA & Insights":
    st.title("Exploratory Data Analysis")
    st.caption("Understand distributions, categories and relationships.")
    if data.columns.duplicated().any():
        st.warning("EDA column selection is disabled because the dataset contains duplicate column names. Rename duplicate headers in the source file and upload it again.")
        st.stop()

    include_ids = st.checkbox("Include identifier columns in statistical analysis (not recommended)", value=False)
    id_cols = identifier_columns(data)
    analysis_data = data if include_ids else data.drop(columns=[c for c in id_cols if c in data.columns], errors="ignore")
    if id_cols and not include_ids:
        st.caption("Identifier columns excluded by default: " + ", ".join(map(str, id_cols)))

    roles = infer_column_roles(analysis_data)
    categorical_cols = roles.loc[roles["Role"].isin(["Categorical", "Numeric category", "Boolean"]), "Column"].tolist()
    numeric_cols = roles.loc[roles["Role"] == "Numeric measure", "Column"].tolist()

    st.markdown("### Numeric summary")
    display_dataframe(get_summary(analysis_data[numeric_cols]), width="stretch")
    current_eda_results = []
    c1, c2 = st.columns(2)
    with c1:
        if categorical_cols:
            cat = st.selectbox("Frequency column", categorical_cols)
            freq = analysis_data[cat].value_counts(dropna=False).head(20).rename_axis(cat).reset_index(name="Count")
            display_dataframe(freq, width="stretch")
    with c2:
        if categorical_cols and numeric_cols:
            group = st.selectbox("Group by", categorical_cols, key="group")
            metric = st.selectbox("Measure column", numeric_cols)
            aggregations = st.multiselect("Aggregation operations",
                ["rows", "count", "sum", "mean", "median", "min", "max", "std", "nunique"],
                default=["rows", "count", "mean", "median"])
            st.caption("Rows = total records in each group. Count = non-missing values in the selected measure column. Standard deviation uses ddof=1.")
            group_result = get_group_analysis(analysis_data, group, metric, aggregations or ["rows"])
            display_dataframe(group_result, width="stretch")
            current_eda_results.append(f"Grouped by {group}; measure {metric}:\\n{group_result.to_string(index=False)}")

    st.markdown("### Relationship between two columns")
    r1, r2 = st.columns(2)
    if len(analysis_data.columns) >= 2:
        a = r1.selectbox("First column", analysis_data.columns.tolist())
        b = r2.selectbox("Second column", analysis_data.columns.tolist(), index=1)
        include_missing = st.checkbox("Include missing values as an explicit category in cross-tabulation", value=False)
        if a != b:
            title, table = get_relationship(analysis_data, a, b, include_missing=include_missing)
            st.write(title)
            display_dataframe(table, width="stretch")
            current_eda_results.append(f"{title}:\\n{table.to_string()}")
    else:
        st.info("At least two columns are required for relationship analysis.")

    st.session_state["group_results"] = current_eda_results
    st.markdown("### Correlation")
    corr = get_correlation(analysis_data[numeric_cols]) if len(numeric_cols) >= 2 else pd.DataFrame()
    if corr.empty:
        st.info("Correlation needs at least two numeric measure columns.")
    else:
        display_dataframe(corr, width="stretch")

elif page == "Visualization":
    st.title("Visualization Studio")
    st.caption("Select a chart, then choose the columns.")
    visual_data = data.drop(columns=[c for c in identifier_columns(data) if c in data.columns], errors="ignore")
    visual_roles = infer_column_roles(visual_data)
    nums = visual_roles.loc[visual_roles["Role"] == "Numeric measure", "Column"].tolist()
    cats = visual_roles.loc[visual_roles["Role"].isin(["Categorical", "Numeric category", "Boolean"]), "Column"].tolist()
    kind = st.selectbox("Chart type", ["Histogram", "Bar chart", "Pie chart", "Box plot", "Scatter plot", "Line chart", "Correlation heatmap"])
    xcol = ycol = None
    if kind in ["Histogram", "Box plot"]:
        if nums:
            xcol = st.selectbox("Numeric column", nums)
        else:
            st.warning("No numeric measure columns are available for this chart.")
    elif kind in ["Bar chart", "Pie chart"]:
        if cats:
            xcol = st.selectbox("Category column", cats)
        else:
            st.warning("No categorical columns are available for this chart.")
        if kind == "Bar chart" and nums:
            ycol = st.selectbox("Optional numeric value", ["(Count)"] + nums)
    elif kind in ["Scatter plot", "Line chart"]:
        if len(nums) >= 2:
            xcol = st.selectbox("X axis", nums)
            ycol = st.selectbox("Y axis", [c for c in nums if c != xcol])
        else:
            st.warning("At least two numeric measure columns are required.")
    category_limit = st.number_input("Category limit (0 = all categories)", min_value=0, max_value=500, value=20, step=1) if kind in ["Bar chart", "Pie chart"] else 20
    sort = st.selectbox("Category sorting", ["Descending", "Ascending"]) if kind in ["Bar chart", "Pie chart"] else "Descending"
    group_other = st.checkbox("Group remaining categories as Other") if kind in ["Bar chart", "Pie chart"] else False
    if st.button("Generate visualization", type="primary"):
        try:
            fig = make_chart(visual_data, kind, xcol, ycol, category_limit or None, sort, group_other)
            if fig is not None:
                st.session_state["last_chart"] = fig
                st.session_state["visualization_summaries"] = [f"{kind}: X={xcol}, Y={ycol}; rows={len(visual_data)}"]
        except Exception as e:
            st.error(f"Chart could not be generated: {e}")
    if st.session_state.get("last_chart") is not None:
        saved_chart = st.session_state["last_chart"]
        st.plotly_chart(saved_chart, width="stretch")
        st.download_button("Download visualization (HTML)", saved_chart.to_html(include_plotlyjs="cdn").encode("utf-8"),
                           "datascope_visualization.html", "text/html")
        try:
            png_bytes = saved_chart.to_image(format="png", width=1400, height=850)
            st.download_button("Download visualization (PNG)", png_bytes, "datascope_visualization.png", "image/png")
        except Exception:
            st.info("PNG export is unavailable. Install the Kaleido renderer and its supported browser runtime; HTML export remains available.")

elif page == "Preprocessing":
    st.title("Data Preprocessing")
    st.caption("Prepare features for machine learning workflows. Clean missing values before encoding/scaling when appropriate.")
    st.info("Categorical handling: use Label Encoding for ordinal-like single columns, One-Hot Encoding for nominal single-category columns, and Multi-Label One-Hot Encoding for semicolon-separated multi-select columns.")
    with st.form("prep_form"):
        method=st.selectbox("Operation",["Auto Handle Missing Values","Fill missing with mean","Fill missing with median","Fill missing with mode","Fill missing with constant","Drop missing rows","Label Encoding","One-Hot Encoding","Multi-Label One-Hot Encoding","StandardScaler","MinMaxScaler"])
        cols=st.multiselect("Select columns",data.columns.tolist())
        constant=st.text_input("Constant replacement value (used by constant fill/scaling imputation)")
        scale_missing=st.selectbox("Scaling missing-value strategy", ["Median","Mean","Constant","Drop rows","Reject"])
        apply=st.form_submit_button("Run preprocessing",type="primary")
    if apply:
        try:
            result, message=preprocess_data(data,method,cols,fill_constant=constant if constant != "" else None,missing_strategy=scale_missing)
            st.session_state["processed_data"]=result
            st.session_state.setdefault("preprocessing_history", []).append(f"{method}: {cols}; {message}")
            st.success(message)
            display_dataframe(result.head(20),width="stretch")
        except Exception as e: st.error(str(e))
    elif "processed_data" in st.session_state:
        display_dataframe(st.session_state["processed_data"].head(20),width="stretch")

    if "processed_data" in st.session_state:
        st.download_button("Download preprocessed CSV",make_csv(st.session_state["processed_data"]),"datascope_preprocessed.csv","text/csv")

elif page == "Export Center":
    st.title("Export Center")
    st.caption("Download your current working dataset and analysis.")
    st.download_button("Download CSV",make_csv(data),"datascope_cleaned.csv","text/csv")
    st.download_button("Download Excel",make_excel(data),"datascope_cleaned.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    report=make_report(data,st.session_state.get("file_name","dataset"), quality_report(data), cleaning_operations=st.session_state.get("cleaning_history"), preprocessing_operations=st.session_state.get("preprocessing_history"), group_results=st.session_state.get("group_results"), visualization_summaries=st.session_state.get("visualization_summaries"), observations=get_observations(data))
    st.download_button("Download analysis report",report,"datascope_analysis.txt","text/plain")
    st.download_button("Download PDF report",make_pdf_report(data,st.session_state.get("file_name","dataset"), quality_report(data), cleaning_operations=st.session_state.get("cleaning_history"), preprocessing_operations=st.session_state.get("preprocessing_history"), group_results=st.session_state.get("group_results"), visualization_summaries=st.session_state.get("visualization_summaries"), observations=get_observations(data), charts=[st.session_state["last_chart"]] if st.session_state.get("last_chart") is not None else None),
                       "datascope_analysis.pdf","application/pdf")

else:
    st.title("✦ Bonus Lab")
    st.caption("ADVANCED TOOLS / SEPARATE BONUS WORKSPACE")
    st.markdown("## Data Quality Intelligence")
    quality=quality_report(data)
    q1,q2,q3,q4=st.columns(4)
    q1.metric("Completeness",f"{quality['completeness']:.1f}%")
    q2.metric("Duplicate rows",quality["duplicates"])
    q3.metric("Constant columns",len(quality["constant_columns"]))
    q4.metric("High missing columns",len(quality["high_missing"]))
    st.markdown("### Quality findings")
    st.markdown("**Automatic column roles**")
    display_dataframe(quality["role_report"], width="stretch", hide_index=True)
    if not quality["domain_anomaly_report"].empty:
        st.markdown("**Domain anomaly flags**")
        display_dataframe(quality["domain_anomaly_report"], width="stretch", hide_index=True)
    if not quality["outlier_report"].empty:
        st.markdown("**IQR outlier flags**")
        display_dataframe(quality["outlier_report"], width="stretch", hide_index=True)
    st.write("**Columns with more than 40% missing:**",quality["high_missing"] or "None")
    st.write("**Constant columns:**",quality["constant_columns"] or "None")
    display_dataframe(quality["column_report"],width="stretch",hide_index=True)
    st.markdown("### Advanced interactive filtering")
    filter_col=st.selectbox("Choose a column to filter",["(No filter)"]+data.columns.tolist())
    filtered=data.copy()
    if filter_col!="(No filter)":
        values=data[filter_col].dropna().astype(str).unique().tolist()
        values=sorted(values)[:500]
        selected=st.multiselect("Keep selected values",values,default=values[:min(10,len(values))])
        filtered=data[data[filter_col].astype(str).isin(selected)]
    st.caption(f"Filtered view: {len(filtered):,} of {len(data):,} rows")
    display_dataframe(filtered.head(100),width="stretch")
    st.download_button("Download filtered CSV",make_csv(filtered),"datascope_filtered.csv","text/csv")
    st.markdown("### Download quality reports")
    report=make_report(data,st.session_state.get("file_name","dataset"),quality)
    st.download_button("Download quality report (TXT)",report,"datascope_quality_report.txt","text/plain")
    st.download_button("Download quality report (PDF)",make_pdf_report(data,st.session_state.get("file_name","dataset"),quality),
                       "datascope_quality_report.pdf","application/pdf")
    st.info("Bonus tools are intentionally separated from the core workflow.")
