from pathlib import Path
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import streamlit as st
import pandas as pd
import plotly.express as px
from chatbot import chat
from document_reader import read_document, answer_document_question
from analysis_tools import *

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Nilesh Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# AI
# ============================================================

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "llama3.2:3b"


def get_ollama_tags():
    """Return Ollama's installed model list, or None if server is offline."""
    try:
        request = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(request, timeout=2) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def ensure_ollama_running():
    """Check Ollama and start `ollama serve` silently if it is not running."""
    tags = get_ollama_tags()
    if tags is None:
        ollama_exe = shutil.which("ollama")
        if not ollama_exe:
            return False, False, (
                "Ollama was not found in Windows PATH. Install Ollama, "
                "then restart your computer or terminal."
            )

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.Popen(
                [ollama_exe, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
                close_fds=True,
            )
        except OSError as exc:
            return False, False, f"Could not start Ollama automatically: {exc}"

        # Give the local Ollama server time to start.
        for _ in range(15):
            time.sleep(1)
            tags = get_ollama_tags()
            if tags is not None:
                break

    if tags is None:
        return False, False, (
            "Ollama did not start. Close any existing Ollama process and "
            "try opening the app again."
        )

    installed_models = [
        model.get("name", "") for model in tags.get("models", [])
    ]
    model_available = any(
        name == OLLAMA_MODEL or name.startswith(OLLAMA_MODEL + ":")
        for name in installed_models
    )
    return True, model_available, None


ollama_running, ollama_model_available, ollama_error = ensure_ollama_running()



# ============================================================
# TITLE
# ============================================================

st.title("🤖 Welcome to Nilesh AI")

if ollama_running:
    if ollama_model_available:
        st.success(f"Nilesh AI is ready...! please upload your Dataset")
    else:
        st.warning(
            f"Ollama is running, but model `{OLLAMA_MODEL}` is not installed. "
        )
else:
    st.error(ollama_error or "Ollama is not available.")
    st.stop()


st.write(
    "Upload your dataset and perform data analysis and visualization."
)


# ============================================================
# ONE FILE UPLOAD AREA
# ============================================================

uploaded_file = st.file_uploader(
    "📁 Upload your dataset or document",
    type=["csv", "xlsx", "xls", "txt", "pdf"]
)

# Keep these variables available to the shared AI question box.
df = None
document_text = None
file_type = None

# ============================================================
# AUTOMATIC FILE DETECTION AND LOADING
# ============================================================

if uploaded_file is not None:
    file_type = Path(uploaded_file.name).suffix.lower()

    try:
        if file_type == ".csv":
            df = pd.read_csv(uploaded_file)

        elif file_type in (".xlsx", ".xls"):
            df = pd.read_excel(uploaded_file)

        elif file_type in (".txt", ".pdf"):
            document_text = read_document(uploaded_file)
            st.success(f"Successfully uploaded document: {uploaded_file.name}")
            st.subheader("📄 Document Preview")
            preview = document_text[:5000]
            st.text_area(
                "Extracted text (preview)",
                value=preview,
                height=260,
                disabled=True
            )
            if len(document_text) > 5000:
                st.caption("Preview shortened. The document text is retained for question answering.")

        else:
            st.error("Unsupported file format. Please upload CSV, Excel, TXT, or PDF.")

        # Show the existing Pandas dashboard only for tabular files.
        if df is not None:
            if df.empty:
                st.warning("The uploaded dataset is empty.")
            else:
                st.success(
                    f"Successfully uploaded: {uploaded_file.name}"
                )


                # ====================================================
                # DATASET INFORMATION
                # ====================================================

                st.subheader("📊 Dataset Information")

                col1, col2, col3, col4 = st.columns(4)


                with col1:

                    st.metric(
                        "Rows",
                        df.shape[0]
                    )


                with col2:

                    st.metric(
                        "Columns",
                        df.shape[1]
                    )


                with col3:

                    st.metric(
                        "Missing Values",
                        int(df.isnull().sum().sum())
                    )


                with col4:

                    st.metric(
                        "Duplicate Rows",
                        int(df.duplicated().sum())
                    )


                # ====================================================
                # DATA PREVIEW
                # ====================================================

                st.subheader("📋 Dataset Preview")

                st.dataframe(
                    df,
                    use_container_width=True
                )


                # ====================================================
                # COLUMN INFORMATION
                # ====================================================

                st.subheader("🔤 Column Information")

                column_info = pd.DataFrame({

                    "Column":
                        df.columns,

                    "Data Type":
                        [
                            str(df[column].dtype)
                            for column in df.columns
                        ],

                    "Missing Values":
                        [
                            int(df[column].isnull().sum())
                            for column in df.columns
                        ],

                    "Unique Values":
                        [
                            int(df[column].nunique())
                            for column in df.columns
                        ]

                })


                st.dataframe(
                    column_info,
                    use_container_width=True
                )


                # ====================================================
                # IDENTIFY COLUMN TYPES
                # ====================================================

                numeric_columns = df.select_dtypes(
                    include="number"
                ).columns.tolist()


                categorical_columns = df.select_dtypes(
                    include=["object", "category"]
                ).columns.tolist()


                # ====================================================
                # DATA ANALYSIS
                # ====================================================

                st.divider()

                st.header("🔎 Data Analysis")


                analysis_type = st.selectbox(

                    "Select an analysis",

                    [
                        "Select",
                        "Total",
                        "Average",
                        "Maximum",
                        "Minimum",
                        "Count",
                        "Top Values",
                        "Group By"
                    ]
                )


                # ----------------------------------------------------
                # TOTAL
                # ----------------------------------------------------

                if analysis_type == "Total":

                    if numeric_columns:

                        selected_column = st.selectbox(
                            "Select numeric column",
                            numeric_columns
                        )

                        total = df[selected_column].sum()

                        st.success(
                            f"Total {selected_column}: "
                            f"{total:,.2f}"
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ----------------------------------------------------
                # AVERAGE
                # ----------------------------------------------------

                elif analysis_type == "Average":

                    if numeric_columns:

                        selected_column = st.selectbox(
                            "Select numeric column",
                            numeric_columns
                        )

                        average = df[selected_column].mean()

                        st.success(
                            f"Average {selected_column}: "
                            f"{average:,.2f}"
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ----------------------------------------------------
                # MAXIMUM
                # ----------------------------------------------------

                elif analysis_type == "Maximum":

                    if numeric_columns:

                        selected_column = st.selectbox(
                            "Select numeric column",
                            numeric_columns
                        )

                        maximum = df[selected_column].max()

                        st.success(
                            f"Maximum {selected_column}: "
                            f"{maximum:,.2f}"
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ----------------------------------------------------
                # MINIMUM
                # ----------------------------------------------------

                elif analysis_type == "Minimum":

                    if numeric_columns:

                        selected_column = st.selectbox(
                            "Select numeric column",
                            numeric_columns
                        )

                        minimum = df[selected_column].min()

                        st.success(
                            f"Minimum {selected_column}: "
                            f"{minimum:,.2f}"
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ----------------------------------------------------
                # COUNT
                # ----------------------------------------------------

                elif analysis_type == "Count":

                    selected_column = st.selectbox(
                        "Select column",
                        df.columns
                    )

                    count = df[selected_column].count()

                    st.success(
                        f"Number of records: {count:,}"
                    )


                # ----------------------------------------------------
                # TOP VALUES
                # ----------------------------------------------------

                elif analysis_type == "Top Values":

                    if categorical_columns:

                        selected_column = st.selectbox(
                            "Select categorical column",
                            categorical_columns
                        )

                        top_n = st.slider(
                            "Number of values",
                            5,
                            20,
                            10
                        )

                        result = (
                            df[selected_column]
                            .value_counts()
                            .head(top_n)
                            .reset_index()
                        )

                        result.columns = [
                            selected_column,
                            "Count"
                        ]

                        st.dataframe(
                            result,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No categorical columns found."
                        )


                # ----------------------------------------------------
                # GROUP BY
                # ----------------------------------------------------

                elif analysis_type == "Group By":

                    if categorical_columns and numeric_columns:

                        group_column = st.selectbox(
                            "Group by",
                            categorical_columns
                        )

                        value_column = st.selectbox(
                            "Calculate",
                            numeric_columns
                        )

                        calculation = st.selectbox(
                            "Calculation",
                            [
                                "Sum",
                                "Average",
                                "Maximum",
                                "Minimum",
                                "Count"
                            ]
                        )


                        if calculation == "Sum":

                            result = (
                                df.groupby(group_column)[value_column]
                                .sum()
                                .reset_index()
                            )


                        elif calculation == "Average":

                            result = (
                                df.groupby(group_column)[value_column]
                                .mean()
                                .reset_index()
                            )


                        elif calculation == "Maximum":

                            result = (
                                df.groupby(group_column)[value_column]
                                .max()
                                .reset_index()
                            )


                        elif calculation == "Minimum":

                            result = (
                                df.groupby(group_column)[value_column]
                                .min()
                                .reset_index()
                            )


                        else:

                            result = (
                                df.groupby(group_column)[value_column]
                                .count()
                                .reset_index()
                            )


                        st.dataframe(
                            result,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "Group By requires a categorical "
                            "and numeric column."
                        )


                # ====================================================
                # VISUALIZATION
                # ====================================================

                st.divider()

                st.header("📈 Data Visualization")


                chart_type = st.selectbox(

                    "Select Chart Type",

                    [
                        "Bar Chart",
                        "Line Chart",
                        "Pie Chart",
                        "Histogram",
                        "Scatter Plot"
                    ]
                )


                # ====================================================
                # BAR CHART
                # ====================================================

                if chart_type == "Bar Chart":

                    if categorical_columns and numeric_columns:

                        x_column = st.selectbox(
                            "Select category",
                            categorical_columns,
                            key="bar_x"
                        )

                        y_column = st.selectbox(
                            "Select numeric value",
                            numeric_columns,
                            key="bar_y"
                        )


                        grouped_data = (
                            df.groupby(x_column)[y_column]
                            .sum()
                            .reset_index()
                            .sort_values(
                                y_column,
                                ascending=False
                            )
                            .head(20)
                        )


                        fig = px.bar(
                            grouped_data,
                            x=x_column,
                            y=y_column,
                            title=f"{y_column} by {x_column}"
                        )


                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "Bar chart requires categorical "
                            "and numeric columns."
                        )


                # ====================================================
                # LINE CHART
                # ====================================================

                elif chart_type == "Line Chart":

                    if numeric_columns:

                        x_column = st.selectbox(
                            "Select X-axis",
                            df.columns,
                            key="line_x"
                        )

                        y_column = st.selectbox(
                            "Select Y-axis",
                            numeric_columns,
                            key="line_y"
                        )


                        fig = px.line(
                            df,
                            x=x_column,
                            y=y_column,
                            title=f"{y_column} Trend"
                        )


                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ====================================================
                # PIE CHART
                # ====================================================

                elif chart_type == "Pie Chart":

                    if categorical_columns:

                        selected_column = st.selectbox(
                            "Select category",
                            categorical_columns,
                            key="pie_column"
                        )


                        pie_data = (
                            df[selected_column]
                            .value_counts()
                            .head(10)
                            .reset_index()
                        )


                        pie_data.columns = [
                            selected_column,
                            "Count"
                        ]


                        fig = px.pie(
                            pie_data,
                            names=selected_column,
                            values="Count",
                            title=f"{selected_column} Distribution"
                        )


                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No categorical columns found."
                        )


                # ====================================================
                # HISTOGRAM
                # ====================================================

                elif chart_type == "Histogram":

                    if numeric_columns:

                        selected_column = st.selectbox(
                            "Select numeric column",
                            numeric_columns,
                            key="hist_column"
                        )


                        fig = px.histogram(
                            df,
                            x=selected_column,
                            title=f"{selected_column} Distribution"
                        )


                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No numeric columns found."
                        )


                # ====================================================
                # SCATTER PLOT
                # ====================================================

                elif chart_type == "Scatter Plot":

                    if len(numeric_columns) >= 2:

                        x_column = st.selectbox(
                            "Select X-axis",
                            numeric_columns,
                            key="scatter_x"
                        )


                        y_column = st.selectbox(
                            "Select Y-axis",
                            numeric_columns,
                            key="scatter_y"
                        )


                        fig = px.scatter(
                            df,
                            x=x_column,
                            y=y_column,
                            title=f"{y_column} vs {x_column}"
                        )


                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "At least two numeric columns "
                            "are required."
                        )


    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")

# ============================================================
# AI DATA ANALYST
# ============================================================

st.divider()

st.header("🤖 AI Data Analyst")

st.write(
    "Ask questions about your uploaded dataset or uploaded TXT/PDF document."
)

question = st.chat_input(
    "Ask about your dataset or document..."
)

if question:

    # ========================================================
    # USER QUESTION
    # ========================================================

    with st.chat_message("user"):
        st.write(question)

    if uploaded_file is None:
        with st.chat_message("assistant"):
            st.warning("Please upload a CSV, Excel, TXT, or PDF file first.")

    else:
        try:
            with st.spinner("🤖 Reading and answering your question..."):
                if document_text is not None:
                    answer = answer_document_question(
                        question,
                        document_text,
                        uploaded_file.name
                    )
                    response = None
                elif df is not None:
                    response = chat(question, df=df)
                    answer = response.get(
                        "answer",
                        "I could not generate an answer."
                    )
                else:
                    raise ValueError("The uploaded file could not be loaded.")

            with st.chat_message("assistant"):
                st.write(answer)

                # Dataset results and automatic charts.
                if response is not None and response.get("type") == "data":
                    result = response.get("result")

                    if isinstance(result, pd.DataFrame):
                        st.subheader("📋 Results")
                        st.dataframe(result, use_container_width=True)

                        if len(result.columns) >= 2 and len(result) > 0:
                            x_column = result.columns[0]
                            y_column = result.columns[1]

                            if pd.api.types.is_numeric_dtype(result[y_column]):
                                st.subheader("📊 Visualization")

                                if (
                                    x_column == "Period"
                                    or "month" in str(x_column).lower()
                                    or "date" in str(x_column).lower()
                                ):
                                    fig = px.line(
                                        result,
                                        x=x_column,
                                        y=y_column,
                                        markers=True,
                                        title=f"{y_column} over time"
                                    )
                                else:
                                    fig = px.bar(
                                        result,
                                        x=x_column,
                                        y=y_column,
                                        title=f"{y_column} by {x_column}"
                                    )

                                st.plotly_chart(fig, use_container_width=True)

                    elif isinstance(result, (int, float)):
                        st.metric("Result", f"{result:,.2f}")
                    elif result is not None:
                        st.write(result)

        except Exception as e:
            with st.chat_message("assistant"):
                st.error(f"Analysis failed: {e}")

