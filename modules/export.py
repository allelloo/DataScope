"""Safe dataset and analytical report exports."""
from io import BytesIO
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
from modules.analysis import get_summary, get_correlation

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def _safe_spreadsheet_df(df):
    safe = df.copy(deep=True)
    for pos in range(safe.shape[1]):
        series = safe.iloc[:, pos]
        if (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)):
            # Convert categoricals to object before inserting formula-safe strings.
            values = series.astype("object").map(
                lambda value: "'" + value if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES) else value
            )
            safe.isetitem(pos, values)
    return safe


def make_csv(df):
    return _safe_spreadsheet_df(df).to_csv(index=False).encode("utf-8-sig")


def make_excel(df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        _safe_spreadsheet_df(df).to_excel(writer, index=False, sheet_name="Dataset")
    return output.getvalue()


def _profile_lines(df):
    lines = ["COLUMN PROFILE"]
    for pos in range(df.shape[1]):
        s = df.iloc[:, pos]
        lines.append(f"{df.columns[pos]} | type={s.dtype} | missing={int(s.isna().sum())} | unique={int(s.nunique(dropna=True))}")
    return lines


def make_report(df, filename, quality=None, cleaning_operations=None, preprocessing_operations=None,
                group_results=None, visualization_summaries=None, observations=None):
    lines = ["DATASCOPE ANALYSIS REPORT", f"Source: {filename}", f"Rows: {len(df)}", f"Columns: {len(df.columns)}",
             f"Missing cells: {int(df.isna().sum().sum())}", f"Duplicate rows: {int(df.duplicated().sum())}", ""]
    lines += _profile_lines(df)
    lines += ["", "DESCRIPTIVE STATISTICS"]
    stats = get_summary(df)
    lines.append(stats.to_string() if not stats.empty else "No numeric columns available.")
    lines += ["", "FREQUENCY DISTRIBUTIONS"]
    for pos in range(df.shape[1]):
        s = df.iloc[:, pos]
        if not pd.api.types.is_numeric_dtype(s):
            lines += [f"{df.columns[pos]}:", s.value_counts(dropna=False).head(30).to_string()]
    lines += ["", "CORRELATION"]
    corr = get_correlation(df)
    lines.append(corr.to_string() if not corr.empty else "At least two numeric columns are required.")
    if quality:
        lines += ["", "QUALITY SUMMARY", f"Completeness: {quality['completeness']:.1f}%",
                  f"High missing columns: {quality['high_missing']}", f"Constant columns: {quality['constant_columns']}"]
        for key, title in (("role_report", "AUTOMATIC COLUMN ROLES"),
                           ("domain_anomaly_report", "DOMAIN ANOMALY FLAGS"),
                           ("outlier_report", "IQR OUTLIER FLAGS")):
            frame = quality.get(key)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                lines += ["", title, frame.head(100).to_string(index=False)]
    for title, value in (("GROUP / AGGREGATION RESULTS", group_results), ("CLEANING OPERATIONS", cleaning_operations),
                         ("PREPROCESSING OPERATIONS", preprocessing_operations), ("VISUALIZATION SUMMARIES", visualization_summaries),
                         ("ANALYTICAL OBSERVATIONS", observations)):
        if value:
            lines += ["", title, str(value)]
    return "\n".join(lines).encode("utf-8")


def make_pdf_report(df, filename, quality=None, cleaning_operations=None, preprocessing_operations=None,
                    group_results=None, visualization_summaries=None, observations=None, charts=None):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib.enums import TA_LEFT
    buffer = BytesIO()
    page_size = landscape(A4)
    available_width = page_size[0] - 24 * mm
    doc = SimpleDocTemplate(buffer, pagesize=page_size, rightMargin=12*mm, leftMargin=12*mm,
                            topMargin=12*mm, bottomMargin=12*mm)
    styles = getSampleStyleSheet()
    small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=7, leading=9, alignment=TA_LEFT)
    xml = lambda value: escape(str(value))
    story = [Paragraph("DataScope Analysis Report", styles["Title"]),
             Paragraph(f"Source file: {xml(filename)}", styles["Normal"]), Spacer(1, 8)]
    summary = [["Metric", "Value"], ["Rows", f"{len(df):,}"], ["Columns", str(len(df.columns))],
               ["Missing cells", f"{int(df.isna().sum().sum()):,}"], ["Duplicate rows", f"{int(df.duplicated().sum()):,}"]]
    if quality: summary.append(["Completeness", f"{quality['completeness']:.1f}%"])
    table = Table(summary, colWidths=[55*mm, 40*mm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0), colors.HexColor("#17233b")),
                               ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),
                               ("PADDING",(0,0),(-1,-1),5)]))
    story += [table, Spacer(1, 10), Paragraph("Column profile", styles["Heading2"])]
    profile = [["Column", "Type", "Missing", "Missing %", "Unique"]]
    for pos in range(df.shape[1]):
        s = df.iloc[:, pos]
        profile.append([Paragraph(xml(str(df.columns[pos])[:80]), small), str(s.dtype), str(int(s.isna().sum())),
                        f"{s.isna().mean()*100:.1f}%", str(int(s.nunique(dropna=True)))])
    ptable = Table(profile, repeatRows=1, colWidths=[85*mm, 35*mm, 25*mm, 25*mm, 25*mm])
    ptable.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dbeafe")),
                                ("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7),
                                ("VALIGN",(0,0),(-1,-1),"TOP"),("PADDING",(0,0),(-1,-1),4)]))
    story.append(ptable)
    if quality:
        for key, title in (("role_report", "Automatic column roles"),
                           ("domain_anomaly_report", "Domain anomaly flags"),
                           ("outlier_report", "IQR outlier flags")):
            frame = quality.get(key)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                story += [Spacer(1, 8), Paragraph(title, styles["Heading2"])]
                rows = [[Paragraph(xml(str(c)), small) for c in frame.columns]]
                for _, record in frame.head(40).iterrows():
                    rows.append([Paragraph(xml(str(v))[:220], small) for v in record.tolist()])
                widths = [available_width / max(1, len(rows[0]))] * len(rows[0])
                table_extra = Table(rows, repeatRows=1, colWidths=widths, splitByRow=1)
                table_extra.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.3,colors.grey),
                                                 ("FONTSIZE",(0,0),(-1,-1),6),
                                                 ("VALIGN",(0,0),(-1,-1),"TOP")]))
                story.append(table_extra)
    stats = get_summary(df)
    if not stats.empty:
        story += [Spacer(1, 10), Paragraph("Descriptive statistics", styles["Heading2"])]
        rows = [["Column"] + list(stats.columns)]
        for idx, row in stats.iterrows():
            vals = [", ".join(map(str, v)) if isinstance(v, list) else ("" if pd.isna(v) else str(v)) for v in row]
            rows.append([str(idx)[:30]] + vals)
        # Explicit widths keep wide statistical tables inside the landscape page.
        stat_widths = [available_width / max(1, len(rows[0]))] * len(rows[0])
        rows = [[Paragraph(xml(str(cell))[:500], small) for cell in row] for row in rows]
        st = Table(rows, repeatRows=1, colWidths=stat_widths, splitByRow=1)
        st.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),6),
                                ("VALIGN",(0,0),(-1,-1),"TOP"),
                                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e2e8f0"))]))
        story.append(st)
    story += [Spacer(1, 10), Paragraph("Categorical frequency distributions (top 20)", styles["Heading2"])]
    for pos in range(df.shape[1]):
        s = df.iloc[:, pos]
        if not pd.api.types.is_numeric_dtype(s):
            freq = s.value_counts(dropna=False).head(20)
            story.append(Paragraph(xml(f"{str(df.columns[pos])}: " + "; ".join(f"{k}: {v}" for k,v in freq.items())), small))
    corr = get_correlation(df)
    if not corr.empty:
        story += [Spacer(1, 10), Paragraph("Correlation matrix", styles["Heading2"])]
        cr = [["Column"] + [str(c)[:18] for c in corr.columns]]
        cr += [[str(idx)[:18]] + ["" if pd.isna(v) else f"{v:.3f}" for v in row] for idx,row in zip(corr.index,corr.values)]
        corr_widths = [available_width / max(1, len(cr[0]))] * len(cr[0])
        cr = [[Paragraph(xml(str(cell))[:80], small) for cell in row] for row in cr]
        ct = Table(cr, repeatRows=1, colWidths=corr_widths, splitByRow=1)
        ct.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),6),
                                ("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(ct)
    sections = [("Quality findings", quality), ("Cleaning operations", cleaning_operations),
                ("Preprocessing operations", preprocessing_operations), ("Group / aggregation results", group_results),
                ("Visualization summaries", visualization_summaries), ("Analytical observations", observations)]
    for title, value in sections:
        if value:
            story += [Spacer(1, 8), Paragraph(title, styles["Heading2"]), Paragraph(xml(value), small)]
    for chart in (charts or []):
        try:
            image_data = chart.to_image(format="png", width=1000, height=600)
            story += [PageBreak(), Paragraph("Generated visualization", styles["Heading2"]), Image(BytesIO(image_data), width=230*mm, height=138*mm)]
        except Exception:
            story.append(Paragraph("A chart image was not embedded because the image-rendering dependency is unavailable.", small))
    doc.build(story)
    return buffer.getvalue()
