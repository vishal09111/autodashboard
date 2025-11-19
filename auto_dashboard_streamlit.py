"""
auto_dashboard_streamlit.py

Streamlit app:
- Upload one or more files (CSV, Excel, JSON)
- Excel: reads ALL sheets, each sheet becomes its own table
- Choose a table to analyze or merge all tables into one dataframe
- Auto-detect column types (editable)
- Suggest & rank chart types grouped by category (Time, Geo, Relationship, Text, Specialized, Insights)
- Preview charts with Plotly
- Suggest Power BI-style relationships between tables
  (which columns to relate + inferred cardinality)

Run:
    pip install streamlit pandas plotly python-dateutil openpyxl
    streamlit run auto_dashboard_streamlit.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from dateutil.parser import parse as dtparse
import re
from collections import defaultdict
from itertools import combinations

st.set_page_config(page_title="Auto Chart Suggester", layout="wide")

# ---------- Helpers ----------
TYPE_OPTIONS = ["numeric", "datetime", "categorical", "text", "bool", "geo"]



def guess_type_series(s: pd.Series):
    """Return guessed type: numeric, datetime, categorical, text, bool, geo"""
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    # try parse as datetime by sampling values
    sample = s.dropna().astype(str).head(50)
    if len(sample) >= 1:
        n_parsed = 0
        for v in sample:
            try:
                if re.search(r"\d", v):
                    dtparse(v)
                    n_parsed += 1
            except Exception:
                pass
        if n_parsed >= max(1, int(len(sample) * 0.5)):
            return "datetime"
    # detect geo-like by column name
    if any(
        re.search(
            r"lat|lon|latitude|longitude|latlon|location|geo|address|city|state|country|postal",
            c,
            re.IGNORECASE,
        )
        for c in s.name.split()
    ):
        return "geo"
    # treat object with many uniques as text
    nunique = s.nunique(dropna=True)
    if nunique > max(50, 0.2 * len(s)):
        return "text"
    return "categorical"


def summarize_df(df: pd.DataFrame, overrides: dict):
    cols = []
    for c in df.columns:
        ser = df[c]
        typ = overrides.get(c) if overrides and c in overrides else guess_type_series(ser)
        cols.append(
            {
                "name": c,
                "type": typ,
                "n_unique": int(ser.nunique(dropna=True)),
                "n_missing": int(ser.isna().sum()),
                "sample_values": list(ser.dropna().astype(str).head(5)),
            }
        )
    return pd.DataFrame(cols)


def base_score(chart):
    score_map = {
        "kpi": 100,
        "timeseries": 95,
        "line": 90,
        "histogram": 80,
        "box": 78,
        "bar": 80,
        "stacked_bar": 75,
        "scatter": 85,
        "heatmap": 78,
        "pivot_heatmap": 72,
        "box_by_cat": 76,
        "freq_table": 65,
        "pie": 60,
        "map": 82,
        "wordcloud": 50,
        "treemap": 68,
        "sankey": 60,
        "waterfall": 62,
        "anomaly": 70,
        "correlation_insight": 88,
        "top_k": 75,
    }
    return score_map.get(chart, 50)


def score_suggestion(s):
    sc = base_score(s.get("chart", ""))
    if any("time" in t.lower() or "date" in t.lower() for t in s.get("title", "").split()):
        sc += 5
    if len(s.get("columns", [])) > 1 and s.get("chart") in (
        "scatter",
        "heatmap",
        "pivot_heatmap",
        "box_by_cat",
    ):
        sc += 6
    return sc


def categorize_chart(s):
    chart = s.get("chart", "")
    if chart in ("timeseries", "line"):
        return "Time"
    if chart in ("map",):
        return "Geo"
    if chart in ("scatter", "heatmap", "pivot_heatmap", "correlation_heatmap", "box_by_cat"):
        return "Relationship"
    if chart in ("wordcloud", "freq_table"):
        return "Text"
    if chart in ("treemap", "sankey", "waterfall", "stacked_bar", "pie", "box", "histogram", "kpi"):
        return "Specialized"
    if chart in ("anomaly", "correlation_insight", "top_k", "kpi"):
        return "Insights"
    return "Other"


def suggest_charts_for_columns(summary_df):
    suggestions = []
    cols = summary_df.to_dict("records")

    def find_by_type(t):
        return [c["name"] for c in cols if c["type"] == t]

    numeric = find_by_type("numeric")
    cat = find_by_type("categorical")
    dt = find_by_type("datetime")
    text = find_by_type("text")
    bools = find_by_type("bool")
    geo = find_by_type("geo")

    # Per-column suggestions
    for c in cols:
        name, typ = c["name"], c["type"]
        if typ == "numeric":
            suggestions.append(
                {
                    "title": f"Histogram of {name}",
                    "columns": [name],
                    "chart": "histogram",
                    "reason": "Distribution of numeric values.",
                }
            )
            suggestions.append(
                {
                    "title": f"Box plot of {name}",
                    "columns": [name],
                    "chart": "box",
                    "reason": "Median, quartiles and outliers.",
                }
            )
            if dt:
                suggestions.append(
                    {
                        "title": f"Trend of {name} over time",
                        "columns": [dt[0], name],
                        "chart": "line",
                        "reason": "Numeric measure over time.",
                    }
                )
            suggestions.append(
                {
                    "title": f"Top 10 highest {name}",
                    "columns": [name],
                    "chart": "top_k",
                    "reason": "Highlight highest values.",
                }
            )
        if typ == "categorical":
            suggestions.append(
                {
                    "title": f"Bar chart of {name}",
                    "columns": [name],
                    "chart": "bar",
                    "reason": "Counts per category.",
                }
            )
            suggestions.append(
                {
                    "title": f"Pie/Donut of {name}",
                    "columns": [name],
                    "chart": "pie",
                    "reason": "Share of categories.",
                }
            )
            if len(cat) > 1:
                other = [x for x in cat if x != name]
                if other:
                    suggestions.append(
                        {
                            "title": f"Stacked bar: {name} by {other[0]}",
                            "columns": [name, other[0]],
                            "chart": "stacked_bar",
                            "reason": "Composition across another category.",
                        }
                    )
        if typ == "datetime":
            suggestions.append(
                {
                    "title": f"Events over time ({name})",
                    "columns": [name],
                    "chart": "timeseries",
                    "reason": "Counts/trends by time (day/week/month).",
                }
            )
        if typ == "text":
            suggestions.append(
                {
                    "title": f"Frequent terms in {name}",
                    "columns": [name],
                    "chart": "wordcloud",
                    "reason": "Most common words/phrases.",
                }
            )
            suggestions.append(
                {
                    "title": f"Top values in {name}",
                    "columns": [name],
                    "chart": "freq_table",
                    "reason": "Most frequent categories.",
                }
            )
        if typ == "bool":
            suggestions.append(
                {
                    "title": f"Pie of {name}",
                    "columns": [name],
                    "chart": "pie",
                    "reason": "True/False proportions.",
                }
            )
        if typ == "geo":
            suggestions.append(
                {
                    "title": f"Map points for {name}",
                    "columns": [name],
                    "chart": "map",
                    "reason": "Plot coordinates or places.",
                }
            )

    # Multi-column relationship suggestions
    if len(numeric) >= 2:
        a, b = numeric[:2]
        suggestions.append(
            {
                "title": f"Scatter plot: {a} vs {b}",
                "columns": [a, b],
                "chart": "scatter",
                "reason": "Relationship between two numeric variables.",
            }
        )
        suggestions.append(
            {
                "title": "Correlation heatmap (numeric columns)",
                "columns": numeric[:6],
                "chart": "heatmap",
                "reason": "Correlations among numeric features.",
            }
        )
        suggestions.append(
            {
                "title": "Correlation insights (top correlated pairs)",
                "columns": numeric[:6],
                "chart": "correlation_insight",
                "reason": "Which numeric features move together.",
            }
        )

    if dt and numeric:
        suggestions.append(
            {
                "title": f"Time series: {numeric[0]} over {dt[0]}",
                "columns": [dt[0], numeric[0]],
                "chart": "line",
                "reason": "Trend of metric over time.",
            }
        )

    if cat and numeric:
        suggestions.append(
            {
                "title": f"Box plot of {numeric[0]} by {cat[0]}",
                "columns": [cat[0], numeric[0]],
                "chart": "box_by_cat",
                "reason": "Distribution of numeric across categories.",
            }
        )

    if len(cat) >= 2:
        suggestions.append(
            {
                "title": f"Pivot heatmap: {cat[0]} x {cat[1]}",
                "columns": [cat[0], cat[1]],
                "chart": "pivot_heatmap",
                "reason": "Counts/avg across two categorical dimensions.",
            }
        )

    # Insights & KPIs
    suggestions.append(
        {
            "title": "KPI summary (Total rows, Missing, Avg numeric)",
            "columns": [],
            "chart": "kpi",
            "reason": "High-level metrics.",
        }
    )
    if numeric:
        suggestions.append(
            {
                "title": f"Top 5 categories by {numeric[0]} (if category exists)",
                "columns": [numeric[0]] + cat[:1],
                "chart": "top_k",
                "reason": "Top contributors to numeric metric.",
            }
        )

    # Specialized visuals
    if cat and numeric:
        suggestions.append(
            {
                "title": f"Treemap: {cat[0]} by {numeric[0]}",
                "columns": [cat[0], numeric[0]],
                "chart": "treemap",
                "reason": "Hierarchical area chart of values.",
            }
        )
    if len(cat) >= 2:
        suggestions.append(
            {
                "title": f"Sankey: flow {cat[0]} → {cat[1]}",
                "columns": [cat[0], cat[1]],
                "chart": "sankey",
                "reason": "Flow between categories (approx).",
            }
        )
    if numeric:
        suggestions.append(
            {
                "title": f"Waterfall for {numeric[0]} (if meaningful)",
                "columns": [numeric[0]],
                "chart": "waterfall",
                "reason": "How parts add up to total.",
            }
        )

    # Deduplicate & score
    seen = set()
    uniq = []
    for s in suggestions:
        if s["title"] not in seen:
            s["score"] = score_suggestion(s)
            s["category"] = categorize_chart(s)
            uniq.append(s)
            seen.add(s["title"])
    uniq = sorted(uniq, key=lambda x: x.get("score", 0), reverse=True)
    return uniq


# ---------- Power BI relationship suggestion helper ----------
def suggest_relationships(table_dict, uniqueness_threshold=0.95, max_unique_check=10000):
    """
    Given dict {table_name: df}, return a DataFrame with suggested relationships
    similar to Power BI modelling:
    - which tables
    - which column
    - cardinality (1 : * , 1 : 1, * : *)
    - direction (dimension -> fact)
    """
    suggestions = []
    table_names = list(table_dict.keys())

    for i in range(len(table_names)):
        for j in range(i + 1, len(table_names)):
            tA, tB = table_names[i], table_names[j]
            dfA, dfB = table_dict[tA], table_dict[tB]

            # common column names
            common_cols = set(dfA.columns) & set(dfB.columns)
            if not common_cols:
                continue

            for col in common_cols:
                sA = dfA[col]
                sB = dfB[col]

                valsA = sA.dropna().unique()
                valsB = sB.dropna().unique()
                if len(valsA) == 0 or len(valsB) == 0:
                    continue

                # limit uniques for performance
                if len(valsA) > max_unique_check:
                    valsA = valsA[:max_unique_check]
                if len(valsB) > max_unique_check:
                    valsB = valsB[:max_unique_check]

                setA = set(valsA)
                setB = set(valsB)
                intersect = setA & setB
                if len(intersect) == 0:
                    continue  # no overlapping keys, not a good relationship

                rowsA = len(dfA)
                rowsB = len(dfB)
                uniqueA = sA.nunique(dropna=True)
                uniqueB = sB.nunique(dropna=True)

                uniq_ratio_A = uniqueA / rowsA if rowsA > 0 else 0
                uniq_ratio_B = uniqueB / rowsB if rowsB > 0 else 0

                # infer cardinality
                if uniq_ratio_A >= uniqueness_threshold and uniq_ratio_B < uniqueness_threshold:
                    cardinality = "1 : *"
                    direction = f"{tA} (1) → {tB} (*)"
                elif uniq_ratio_B >= uniqueness_threshold and uniq_ratio_A < uniqueness_threshold:
                    cardinality = "1 : *"
                    direction = f"{tB} (1) → {tA} (*)"
                elif uniq_ratio_A >= uniqueness_threshold and uniq_ratio_B >= uniqueness_threshold:
                    cardinality = "1 : 1"
                    direction = f"{tA} (1) ↔ {tB} (1)"
                else:
                    cardinality = "* : *"
                    direction = f"{tA} (*) ↔ {tB} (*)"

                match_ratio = len(intersect) / min(len(setA), len(setB))

                suggestions.append(
                    {
                        "Table A": tA,
                        "Table B": tB,
                        "Column": col,
                        "Cardinality": cardinality,
                        "Direction (suggested)": direction,
                        "% of keys matching (approx)": round(match_ratio * 100, 1),
                        "Unique A": int(uniqueA),
                        "Rows A": int(rowsA),
                        "Unique B": int(uniqueB),
                        "Rows B": int(rowsB),
                    }
                )

    if not suggestions:
        return pd.DataFrame()

    return pd.DataFrame(suggestions).sort_values(
        by=["% of keys matching (approx)", "Cardinality"], ascending=[False, True]
    )


# ---------- File reading helper ----------
def read_file_to_tables(uploaded_file):
    """
    Return a dict: {table_name: DataFrame}
    - CSV / JSON => {filename: df}
    - Excel      => {filename — sheet_name: df for each sheet}
    """
    name = uploaded_file.name
    lower = name.lower()
    try:
        if lower.endswith(".csv") or uploaded_file.type == "text/csv":
            return {name: pd.read_csv(uploaded_file)}

        elif lower.endswith((".xls", ".xlsx")):
            # read all sheets
            xls = pd.read_excel(uploaded_file, sheet_name=None)
            tables = {}
            for sheet_name, df_sheet in xls.items():
                table_key = f"{name} — {sheet_name}"
                tables[table_key] = df_sheet
            return tables

        elif lower.endswith(".json") or uploaded_file.type == "application/json":
            return {name: pd.read_json(uploaded_file)}

        else:
            # try CSV fallback
            return {name: pd.read_csv(uploaded_file)}
    except Exception as e:
        st.error(f"Failed to read {uploaded_file.name}: {e}")
        return {}


# ---------- UI ----------
st.title("🧙 Auto Power Bi  Dashboard Chart Suggester")
# st.write(
#     "Upload one or more files (CSV / Excel / JSON). "
#     "Excel files load **all sheets** as separate tables. "
#     "Choose a table to analyze or merge all, edit detected types if needed, "
#     "preview charts, and see Power BI-style relationship suggestions."
# )

left, main = st.columns([1, 3])

with left:
    uploaded_files = st.file_uploader(
        "Upload files (CSV, Excel, JSON). You can select multiple.",
        type=["csv", "xlsx", "xls", "json"],
        accept_multiple_files=True,
    )
    # REMOVED: sample_btn = st.button("Load sample hospital data")
    st.markdown("---")
    st.write("Or paste column names (comma-separated):")
    colnames_input = st.text_area(
        "Column names example: Patient_ID,Age,Gender,Department,Bill_Amount,Admission_Date",
        height=80,
    )
    st.markdown("---")
    top_n = st.slider("Highlight top N overall", min_value=3, max_value=12, value=6)

# session state for overrides
if "type_overrides" not in st.session_state:
    st.session_state.type_overrides = {}

# read uploaded files into a dict of tables
uploaded_dfs = {}

# REMOVED: the entire sample_btn block that created df_sample

if uploaded_files:
    for f in uploaded_files:
        tables = read_file_to_tables(f)  # dict {table_name: df}
        for table_name, df_read in tables.items():
            uploaded_dfs[table_name] = df_read

# If user pasted column names only
if colnames_input and not uploaded_dfs:
    cols = [c.strip() for c in colnames_input.split(",") if c.strip()]
    uploaded_dfs["manual_columns"] = pd.DataFrame(columns=cols)
    st.info("Created empty dataframe with columns: " + ", ".join(cols))

if not uploaded_dfs:
    st.info("Upload one or more files (CSV/Excel/JSON) or paste column names to get suggestions.")
    st.stop()

# Show uploaded tables
file_keys = list(uploaded_dfs.keys())
st.sidebar.subheader("Loaded tables (files/sheets)")
for k in file_keys:
    st.sidebar.write(
        f"- {k} (rows: {len(uploaded_dfs[k])}, cols: {len(uploaded_dfs[k].columns)})"
    )

# ---------- Power BI-style relationship suggestions ----------
if len(uploaded_dfs) > 1:
    st.markdown("---")
    st.subheader("🔗 Suggested Power BI-style relationships between tables")
    rel_df = suggest_relationships(uploaded_dfs)

    if rel_df.empty:
        st.info(
            "No obvious relationships (common columns with overlapping values) "
            "were found between tables."
        )
    else:
        st.dataframe(
            rel_df[
                [
                    "Table A",
                    "Table B",
                    "Column",
                    "Cardinality",
                    "Direction (suggested)",
                    "% of keys matching (approx)",
                ]
            ]
        )
        st.caption(
            "Use these as recommendations in Power BI Model view:\n"
            "- Set the same columns between tables\n"
            "- Apply the suggested cardinality and direction (dimension → fact)."
        )

# ---------- Choose table to analyze ----------
analyze_choice = st.sidebar.selectbox(
    "Choose table to analyze (or MERGE_ALL)", options=["-- Select --"] + file_keys + ["MERGE_ALL"]
)
if analyze_choice == "-- Select --":
    st.info("Pick a table from the sidebar list or choose MERGE_ALL.")
    st.stop()

# If merging, attempt to concat — align columns by name
if analyze_choice == "MERGE_ALL":
    try:
        df = pd.concat(uploaded_dfs.values(), ignore_index=True, sort=False)
        st.sidebar.success(
            f"Merged {len(uploaded_dfs)} tables -> {len(df)} rows, {len(df.columns)} cols"
        )
    except Exception as e:
        st.error("Failed to merge tables: " + str(e))
        st.stop()
else:
    df = uploaded_dfs[analyze_choice]

# Main analysis UI
st.subheader(f"Analyzing: {analyze_choice} — rows: {len(df)}, cols: {len(df.columns)}")
st.dataframe(df.head(10))

# editable detected types
summary = summarize_df(df, st.session_state.type_overrides)
st.subheader("Detected columns & types (change if wrong)")
for r in summary.to_dict("records"):
    col_name = r["name"]
    cols_disp = st.columns([3, 2, 1, 2])
    cols_disp[0].markdown(f"**{col_name}**")
    current = r["type"]
    new_type = cols_disp[1].selectbox(
        "Type",
        TYPE_OPTIONS,
        index=TYPE_OPTIONS.index(current) if current in TYPE_OPTIONS else 0,
        key=f"type_{analyze_choice}_{col_name}",
    )
    if new_type != current:
        st.session_state.type_overrides[col_name] = new_type
        st.experimental_rerun()
    cols_disp[2].write(f"Unique: {r['n_unique']}")
    cols_disp[3].write(f"Missing: {r['n_missing']}")

# recompute suggestions using overrides
summary = summarize_df(df, st.session_state.type_overrides)
suggestions = suggest_charts_for_columns(summary)

st.subheader(f"Overall top {top_n} suggestions")


def render_preview(sugg):
    try:
        chart_type = sugg.get("chart")
        if chart_type == "histogram":
            col = sugg["columns"][0]
            fig = px.histogram(df, x=col, nbins=30, title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "box":
            col = sugg["columns"][0]
            fig = px.box(df, y=col, points="outliers", title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "bar":
            col = sugg["columns"][0]
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "count"]
            fig = px.bar(vc, x=col, y="count", title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "stacked_bar":
            a, b = sugg["columns"][:2]
            cross = pd.crosstab(df[a].fillna("N/A"), df[b].fillna("N/A"))
            fig = px.bar(cross, title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type in ("timeseries", "line"):
            dtcol = sugg["columns"][0]
            try:
                df[dtcol + "_parsed"] = pd.to_datetime(df[dtcol])
                grouped = (
                    df.groupby(pd.Grouper(key=dtcol + "_parsed", freq="M"))
                    .size()
                    .reset_index(name="count")
                )
                fig = px.line(grouped, x=dtcol + "_parsed", y="count", title=sugg["title"])
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error("Failed to parse datetime column: " + str(e))
        elif chart_type == "scatter":
            x, y = sugg["columns"][:2]
            fig = px.scatter(df, x=x, y=y, trendline="ols", title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type in ("heatmap", "pivot_heatmap"):
            cols_n = sugg.get("columns", [])
            if len(cols_n) == 0:
                st.info("No numeric columns available for heatmap.")
            else:
                corr = df[cols_n].select_dtypes(include=[np.number]).corr()
                fig = px.imshow(corr, text_auto=True, title=sugg["title"])
                st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "box_by_cat":
            catcol, numcol = sugg["columns"][:2]
            fig = px.box(df, x=catcol, y=numcol, points="outliers", title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "wordcloud":
            st.info("Word cloud not implemented; showing frequent tokens.")
            col = sugg["columns"][0]
            vc = (
                df[col]
                .dropna()
                .astype(str)
                .str.split(expand=True)
                .stack()
                .value_counts()
                .reset_index()
                .head(50)
            )
            vc.columns = ["term", "count"]
            st.dataframe(vc)
        elif chart_type == "freq_table":
            cols_txt = sugg["columns"]
            for c in cols_txt:
                st.write(f"Top values for {c}:")
                st.dataframe(
                    df[c]
                    .value_counts()
                    .reset_index()
                    .head(20)
                    .rename(columns={c: "count", "index": c})
                )
        elif chart_type == "map":
            col = sugg["columns"][0]
            sample = df[col].dropna().astype(str).head(5).tolist()
            if any("," in s for s in sample):
                coords = (
                    df[col]
                    .dropna()
                    .astype(str)
                    .str.split(",", expand=True)
                    .iloc[:, :2]
                )
                coords.columns = ["lat", "lon"]
                coords = coords.dropna().astype(float)
                fig = px.scatter_mapbox(
                    coords,
                    lat="lat",
                    lon="lon",
                    zoom=4,
                    height=600,
                    title=sugg["title"],
                    mapbox_style="open-street-map",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                counts = (
                    df[col]
                    .value_counts()
                    .reset_index()
                    .rename(columns={"index": col, col: "count"})
                )
                st.dataframe(counts.head(100))
        elif chart_type == "pie":
            col = sugg["columns"][0]
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "count"]
            fig = px.pie(vc, names=col, values="count", title=sugg["title"])
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "kpi":
            st.metric("Total rows", len(df))
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                st.metric("Avg of " + numeric_cols[0], round(df[numeric_cols[0]].mean(), 2))
            st.write("Missing values per column:")
            st.dataframe(
                df.isna()
                .sum()
                .reset_index()
                .rename(columns={0: "missing", "index": "column"})
            )
        elif chart_type == "top_k":
            col0 = sugg["columns"][0] if sugg["columns"] else None
            if col0 and pd.api.types.is_numeric_dtype(df[col0]):
                st.dataframe(df.sort_values(col0, ascending=False).head(10))
            else:
                st.info("Top-K requires a numeric column.")
        elif chart_type == "correlation_insight":
            numerics = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numerics) < 2:
                st.info("Need at least two numeric columns for correlation insights.")
            else:
                corr = df[numerics].corr().abs().stack().reset_index()
                corr.columns = ["a", "b", "corr"]
                corr = corr[corr["a"] != corr["b"]].sort_values("corr", ascending=False)
                st.dataframe(corr.head(10))
        elif chart_type == "treemap":
            catcol, numcol = sugg["columns"][:2]
            try:
                fig = px.treemap(df, path=[catcol], values=numcol, title=sugg["title"])
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error("Treemap error: " + str(e))
        else:
            st.info("Preview not implemented for this chart type yet.")
    except Exception as e:
        st.error("Failed to render preview: " + str(e))


for i, s in enumerate(suggestions[:top_n], start=1):
    st.markdown(f"**{i}. {s['title']}** — *{s['reason']}*  (score {s['score']})")
    if st.button(f"Preview overall #{i}", key=f"ov_preview_{analyze_choice}_{i}"):
        render_preview(s)

# Group suggestions by category and show Top-5 each
st.markdown("---")
st.subheader("Top 5 suggestions per category")
cats = defaultdict(list)
for s in suggestions:
    cats[s["category"]].append(s)

order = ["Time", "Geo", "Relationship", "Text", "Specialized", "Insights", "Other"]
for cat_name in order:
    group = cats.get(cat_name, [])
    if not group:
        continue
    st.markdown(f"#### {cat_name} (top {min(5, len(group))})")
    for i, s in enumerate(group[:5], start=1):
        st.markdown(f"**{i}. {s['title']}** — *{s['reason']}*  (score {s['score']})")
        if st.button(
            f"Preview {cat_name} #{i}: {s['title']}",
            key=f"cat_preview_{analyze_choice}_{cat_name}_{i}",
        ):
            render_preview(s)

st.markdown("---")
st.write(
    "Prototype complete — multi-file & multi-sheet upload, Power BI-style relationship hints, "
    "merge option, grouped suggestions, editable types, and interactive previews."
)
