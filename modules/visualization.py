"""Validated Plotly visualization builders."""
import numpy as np
import pandas as pd
import plotly.express as px


def make_chart(df, kind, xcol=None, ycol=None, category_limit=20, sort="Descending", group_other=False):
    if df.empty: raise ValueError("The dataset has no rows to visualize.")
    if df.columns.duplicated().any(): raise ValueError("Rename duplicate column headers before creating column-based charts.")
    def require(col, label):
        if col is None or col not in df.columns: raise ValueError(f"Select a valid {label} column.")
    def numeric(col):
        require(col, "numeric")
        if not pd.api.types.is_numeric_dtype(df[col]): raise ValueError(f"Column '{col}' must be numeric for this chart.")
        vals = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if vals.empty: raise ValueError(f"Column '{col}' has no finite observations.")
        return vals
    if kind in ("Histogram", "Box plot"):
        numeric(xcol)
        return px.histogram(df, x=xcol, title=f"Distribution of {xcol}") if kind == "Histogram" else px.box(df, y=xcol, title=f"Outlier view: {xcol}")
    if kind in ("Bar chart", "Pie chart"):
        require(xcol, "category")
        is_numeric_bar = kind == "Bar chart" and ycol and ycol != "(Count)"
        if is_numeric_bar:
            numeric(ycol)
            # Keep both means and non-null observation counts so the "Other"
            # bucket is a correctly weighted mean, not a sum of group means.
            grouped = df.groupby(xcol, dropna=False, observed=False)[ycol].agg(["mean", "count"]).reset_index()
            value_col = "mean"
        else:
            labels = df[xcol].astype("string").fillna("(Missing)")
            temp = labels.value_counts(dropna=False).rename_axis(xcol).reset_index(name="Count")
            value_col = "Count"
            grouped = None
        temp = grouped if is_numeric_bar else temp
        temp = temp.sort_values(value_col, ascending=(sort == "Ascending"), na_position="last")
        if category_limit and len(temp) > int(category_limit):
            if group_other:
                remaining = temp.iloc[int(category_limit):]
                if is_numeric_bar:
                    total_count = int(remaining["count"].sum())
                    weighted_sum = (remaining["mean"].fillna(0) * remaining["count"]).sum()
                    other = weighted_sum / total_count if total_count else np.nan
                    other_row = {xcol: "Other", "mean": other, "count": total_count}
                    temp = temp.iloc[:int(category_limit)].copy()
                    temp = pd.concat([temp, pd.DataFrame([other_row])], ignore_index=True)
                else:
                    other = remaining[value_col].sum()
                    temp = temp.iloc[:int(category_limit)].copy()
                    temp.loc[len(temp)] = ["Other", other]
            else:
                temp = temp.head(int(category_limit))
        if kind == "Pie chart": return px.pie(temp, names=xcol, values=value_col, title=f"Share by {xcol}")
        return px.bar(temp, x=xcol, y=value_col, title=f"{value_col} by {xcol}")
    if kind in ("Scatter plot", "Line chart"):
        if xcol == ycol: raise ValueError("Choose two different columns.")
        numeric(xcol); numeric(ycol)
        clean = df[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < 2: raise ValueError("At least two complete observations are required.")
        if kind == "Line chart": clean = clean.sort_values(xcol)
        return px.scatter(clean, x=xcol, y=ycol, title=f"{ycol} vs {xcol}") if kind == "Scatter plot" else px.line(clean, x=xcol, y=ycol, title=f"{ycol} across {xcol}")
    if kind == "Correlation heatmap":
        nums = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        nums = nums.loc[:, nums.nunique(dropna=True) > 1].dropna(axis=1, how="all")
        if nums.shape[1] < 2: raise ValueError("A correlation heatmap requires at least two non-constant numeric columns with usable values.")
        corr = nums.corr(min_periods=2)
        if corr.notna().sum().sum() < 4: raise ValueError("Insufficient paired observations to calculate meaningful correlations.")
        return px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation heatmap", zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
    raise ValueError(f"Unsupported chart type: {kind}")
