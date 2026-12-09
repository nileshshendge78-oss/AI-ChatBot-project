import json
import re
import ollama
import pandas as pd

from analysis_tools import (
    apply_filters,
    calculate_aggregation,
    grouped_analysis,
    date_analysis,
    top_bottom,
    calculate_correlation,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "llama3.2:3b"
OLLAMA_CLIENT = ollama.Client(
    host="http://127.0.0.1:11434"
)

# ============================================================
# GENERAL HELPERS
# ============================================================

def clean_json(text):
    """Clean an Ollama response before JSON parsing."""

    if not text:
        return ""

    text = text.strip()

    # Remove markdown code fences
    text = re.sub(
        r"^```(?:json)?",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"```$",
        "",
        text
    )

    text = text.strip()

    # Extract JSON object if there is extra text
    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end >= 0:
        text = text[start:end + 1]

    return text.strip()


def call_ollama(messages):
    """Send messages to Ollama."""

    response = OLLAMA_CLIENT.chat(
        model=MODEL_NAME,
        messages=messages
    )

    return response["message"]["content"].strip()


# ============================================================
# DATASET INFORMATION
# ============================================================

def get_dataset_info(df):
    """
    Create information about the uploaded dataset.

    This information is given to Ollama so it can understand
    what columns are available.
    """

    if df is None or df.empty:
        return {
            "available": False,
            "message": "No dataset is currently uploaded."
        }

    columns = []

    for column in df.columns:

        series = df[column]

        info = {
            "name": str(column),
            "dtype": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "unique_values": int(series.nunique())
        }

        # Give AI a small sample of values
        try:

            values = (
                series
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            info["sample_values"] = values[:15]

        except Exception:
            info["sample_values"] = []

        columns.append(info)

    return {
        "available": True,
        "rows": int(len(df)),
        "columns": columns
    }


# ============================================================
# INTENT ROUTER
# ============================================================

def detect_intent(question, df):
    """
    Ask Ollama whether the user wants normal conversation
    or analysis of the uploaded dataset.

    Returns:
        general
        data
    """

    dataset_info = get_dataset_info(df)

    prompt = f"""
You are the intent router for an AI Data Analyst chatbot.

Determine whether the user's question requires analyzing
the uploaded dataset.

USER QUESTION:
{question}

DATASET INFORMATION:
{json.dumps(dataset_info, default=str)}

Return ONLY valid JSON.

Use exactly this format:

{{
    "intent": "general"
}}

OR

{{
    "intent": "data"
}}

Choose "data" ONLY when the user is asking about information
that can be found or calculated from the uploaded dataset.

Examples:

"Hello"
=> general

"How are you?"
=> general

"What is Python?"
=> general

"Explain SQL joins"
=> general

"Write a Python program"
=> general

"Which product generated the most sales?"
=> data

"Who bought the laptop?"
=> data

"Show sales by month"
=> data

"What is the average transaction amount?"
=> data

"Show me customers who spent more than 10000"
=> data

If the question does not require the uploaded dataset,
choose general.
"""

    try:

        response = call_ollama(
            [
                {
                    "role": "system",
                    "content": (
                        "You classify user intent. "
                        "Return JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        response = clean_json(response)

        data = json.loads(response)

        intent = data.get(
            "intent",
            "general"
        )

        if intent not in ["general", "data"]:
            return "general"

        return intent

    except Exception:

        # If AI router fails, use a small fallback.
        question_lower = question.lower()

        data_words = [
            "dataset",
            "csv",
            "excel",
            "column",
            "row",
            "transaction",
            "sales",
            "revenue",
            "product",
            "customer",
            "amount",
            "average",
            "total",
            "highest",
            "lowest",
            "top",
            "bottom",
            "bought",
            "purchased",
            "show me",
        ]

        if any(
            word in question_lower
            for word in data_words
        ):
            return "data"

        return "general"


# ============================================================
# DATA ANALYSIS PLAN
# ============================================================

def create_analysis_plan(question, df):
    """
    Ask Ollama to convert a data question into a structured
    Pandas analysis plan.
    """

    dataset_info = get_dataset_info(df)

    prompt = f"""
You are a Data Analyst planning engine.

The user has asked a question about an uploaded dataset.

USER QUESTION:
{question}

DATASET:
{json.dumps(dataset_info, default=str, indent=2)}

Your job is to create a JSON plan.

Do NOT calculate the answer.

Pandas will perform the actual calculation.

Return ONLY valid JSON.

Available operations:

1. filter

Use when the user wants specific rows.

Example:

{{
    "operation": "filter",
    "filters": [
        {{
            "column": "Product",
            "operator": "equals",
            "value": "Laptop"
        }}
    ],
    "select_columns": [
        "Customer Name"
    ],
    "limit": 100
}}

2. aggregate

Use for sum, average, minimum, maximum or count.

Example:

{{
    "operation": "aggregate",
    "filters": [],
    "aggregation": {{
        "function": "average",
        "column": "Amount"
    }}
}}

3. groupby

Use for questions such as:

"Which product generated the most sales?"

Example:

{{
    "operation": "groupby",
    "group_by": ["Product"],
    "aggregation": {{
        "function": "sum",
        "column": "Amount"
    }},
    "sort": "descending",
    "limit": 1
}}

4. date_analysis

Use for:

"Show sales by month"

Example:

{{
    "operation": "date_analysis",
    "date_column": "Sale Date",
    "period": "month",
    "aggregation": {{
        "function": "sum",
        "column": "Amount"
    }}
}}

5. top_bottom

Example:

{{
    "operation": "top_bottom",
    "column": "Amount",
    "mode": "top",
    "limit": 5
}}

6. correlation

Example:

{{
    "operation": "correlation",
    "column1": "Amount",
    "column2": "Quantity"
}}

Rules:

- Use ONLY columns that exist.
- Never invent column names.
- Use the actual spelling of dataset columns.
- Do not calculate values.
- Return JSON only.
"""

    response = call_ollama(
        [
            {
                "role": "system",
                "content": (
                    "You are a Data Analyst planning engine. "
                    "Return valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    response = clean_json(response)

    try:

        plan = json.loads(response)

    except json.JSONDecodeError:

        raise ValueError(
            "The AI could not create a valid data analysis plan."
        )

    if not isinstance(plan, dict):
        raise ValueError(
            "The AI returned an invalid analysis plan."
        )

    return plan


# ============================================================
# PLAN VALIDATION
# ============================================================

def validate_plan(plan, df):

    if not isinstance(plan, dict):
        return False, "Invalid plan."

    operation = plan.get("operation")

    allowed = [
        "filter",
        "aggregate",
        "groupby",
        "date_analysis",
        "top_bottom",
        "correlation"
    ]

    if operation not in allowed:

        return False, (
            f"Unsupported operation: {operation}"
        )

    columns = list(df.columns)

    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    if operation == "filter":

        for item in plan.get("filters", []):

            column = item.get("column")

            if column not in columns:

                return False, (
                    f"Column '{column}' does not exist."
                )

        for column in plan.get(
            "select_columns",
            []
        ):

            if column not in columns:

                return False, (
                    f"Column '{column}' does not exist."
                )

    # --------------------------------------------------------
    # AGGREGATE
    # --------------------------------------------------------

    elif operation == "aggregate":

        aggregation = plan.get(
            "aggregation",
            {}
        )

        column = aggregation.get("column")

        if column is not None and column not in columns:

            return False, (
                f"Column '{column}' does not exist."
            )

    # --------------------------------------------------------
    # GROUPBY
    # --------------------------------------------------------

    elif operation == "groupby":

        for column in plan.get(
            "group_by",
            []
        ):

            if column not in columns:

                return False, (
                    f"Column '{column}' does not exist."
                )

        aggregation = plan.get(
            "aggregation",
            {}
        )

        column = aggregation.get("column")

        if column not in columns:

            return False, (
                f"Column '{column}' does not exist."
            )

    # --------------------------------------------------------
    # DATE
    # --------------------------------------------------------

    elif operation == "date_analysis":

        date_column = plan.get(
            "date_column"
        )

        if date_column not in columns:

            return False, (
                f"Date column '{date_column}' does not exist."
            )

        aggregation = plan.get(
            "aggregation",
            {}
        )

        column = aggregation.get("column")

        if column not in columns:

            return False, (
                f"Column '{column}' does not exist."
            )

    # --------------------------------------------------------
    # TOP / BOTTOM
    # --------------------------------------------------------

    elif operation == "top_bottom":

        column = plan.get("column")

        if column not in columns:

            return False, (
                f"Column '{column}' does not exist."
            )

    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    elif operation == "correlation":

        column1 = plan.get("column1")
        column2 = plan.get("column2")

        if column1 not in columns:
            return False, (
                f"Column '{column1}' does not exist."
            )

        if column2 not in columns:
            return False, (
                f"Column '{column2}' does not exist."
            )

    return True, "Valid"


# ============================================================
# EXECUTE DATA ANALYSIS
# ============================================================

def execute_plan(plan, df):

    valid, message = validate_plan(
        plan,
        df
    )

    if not valid:
        raise ValueError(message)

    operation = plan["operation"]

    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    if operation == "filter":

        result = df.copy()

        filters = plan.get(
            "filters",
            []
        )

        if filters:

            result = apply_filters(
                result,
                filters
            )

        select_columns = plan.get(
            "select_columns"
        )

        if select_columns:

            result = result[
                select_columns
            ]

        limit = plan.get("limit")

        if limit:

            result = result.head(
                int(limit)
            )

        return result

    # --------------------------------------------------------
    # AGGREGATE
    # --------------------------------------------------------

    if operation == "aggregate":

        working_df = df.copy()

        filters = plan.get(
            "filters",
            []
        )

        if filters:

            working_df = apply_filters(
                working_df,
                filters
            )

        aggregation = plan.get(
            "aggregation",
            {}
        )

        function = aggregation.get(
            "function",
            "count"
        )

        column = aggregation.get(
            "column"
        )

        return calculate_aggregation(
            working_df,
            column,
            function
        )

    # --------------------------------------------------------
    # GROUPBY
    # --------------------------------------------------------

    if operation == "groupby":

        working_df = df.copy()

        filters = plan.get(
            "filters",
            []
        )

        if filters:

            working_df = apply_filters(
                working_df,
                filters
            )

        group_by = plan.get(
            "group_by",
            []
        )

        aggregation = plan.get(
            "aggregation",
            {}
        )

        function = aggregation.get(
            "function",
            "sum"
        )

        column = aggregation.get(
            "column"
        )

        sort = plan.get(
            "sort",
            "descending"
        )

        limit = plan.get(
            "limit"
        )

        return grouped_analysis(
            working_df,
            group_by,
            column,
            function,
            sort=sort,
            limit=limit
        )

    # --------------------------------------------------------
    # DATE ANALYSIS
    # --------------------------------------------------------

    if operation == "date_analysis":

        working_df = df.copy()

        filters = plan.get(
            "filters",
            []
        )

        if filters:

            working_df = apply_filters(
                working_df,
                filters
            )

        return date_analysis(
            working_df,
            plan["date_column"],
            plan.get(
                "period",
                "month"
            ),
            plan["aggregation"]["column"],
            plan["aggregation"].get(
                "function",
                "sum"
            )
        )

    # --------------------------------------------------------
    # TOP / BOTTOM
    # --------------------------------------------------------

    if operation == "top_bottom":

        return top_bottom(
            df,
            plan["column"],
            plan.get(
                "mode",
                "top"
            ),
            int(
                plan.get(
                    "limit",
                    5
                )
            )
        )

    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    if operation == "correlation":

        return calculate_correlation(
            df,
            plan["column1"],
            plan["column2"]
        )

    raise ValueError(
        "Unknown analysis operation."
    )


# ============================================================
# GENERAL AI CHAT
# ============================================================

def general_chat(
    question,
    chat_history=None,
    df=None
):
    """
    Normal conversational AI.

    This is what allows the chatbot to answer questions that
    have nothing to do with the uploaded dataset.
    """

    dataset_info = get_dataset_info(df)

    messages = [
        {
            "role": "system",
            "content": f"""
You are a helpful AI assistant and Data Analyst.

You can have normal conversations.

You can answer questions about:
- Python
- SQL
- Excel
- Power BI
- Data Analysis
- Statistics
- Programming
- General knowledge
- Learning
- Career preparation
- Everyday questions

You can also analyze a CSV or Excel dataset when the user
asks about the uploaded data.

Current dataset information:

{json.dumps(dataset_info, default=str)}

Important:

- Answer naturally.
- Do not pretend every question is about the dataset.
- If the user asks a general question, answer normally.
- If the user asks about the dataset, the application will
  separately perform the actual Pandas calculation.
- Do not invent dataset results.
"""
        }
    ]

    # Add previous conversation
    if chat_history:

        for item in chat_history:

            if isinstance(item, dict):

                role = item.get("role")
                content = item.get("content")

                if role in ["user", "assistant"] and content:

                    messages.append(
                        {
                            "role": role,
                            "content": content
                        }
                    )

    messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    return call_ollama(messages)


# ============================================================
# NATURAL DATA ANSWER
# ============================================================

def generate_final_answer(
    question,
    plan,
    result
):
    """
    Let Ollama explain the verified Pandas result naturally.
    """

    if isinstance(result, pd.DataFrame):

        if result.empty:

            result_text = "No matching records."

        else:

            result_text = result.to_string(
                index=False
            )

    elif isinstance(result, pd.Series):

        result_text = result.to_string()

    else:

        result_text = str(result)

    prompt = f"""
You are a professional Data Analyst.

The user's question was:

{question}

The application already performed the calculation using
Pandas.

Here is the verified result:

{result_text}

Explain the result naturally.

Rules:

- Do not invent information.
- Do not change numbers.
- Do not perform a different calculation.
- Answer the exact question.
- Be concise but useful.
- If the result is a table, explain the important finding
  and let the application display the table.
"""

    return call_ollama(
        [
            {
                "role": "system",
                "content": (
                    "You explain verified data analysis "
                    "results naturally."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )


# ============================================================
# MAIN CHAT FUNCTION
# ============================================================

def chat(
    question,
    df=None,
    chat_history=None
):
    """
    Main chatbot function.

    This is the function that decides whether the user wants
    normal conversation or data analysis.
    """

    question = str(question).strip()

    if not question:

        return {
            "type": "general",
            "answer": "How can I help you?",
            "plan": None,
            "result": None
        }

    # --------------------------------------------------------
    # NO DATASET
    # --------------------------------------------------------

    if df is None or df.empty:

        answer = general_chat(
            question,
            chat_history,
            None
        )

        return {
            "type": "general",
            "answer": answer,
            "plan": None,
            "result": None
        }

    # --------------------------------------------------------
    # DETECT INTENT
    # --------------------------------------------------------

    intent = detect_intent(
        question,
        df
    )

    # --------------------------------------------------------
    # GENERAL QUESTION
    # --------------------------------------------------------

    if intent == "general":

        answer = general_chat(
            question,
            chat_history,
            df
        )

        return {
            "type": "general",
            "answer": answer,
            "plan": None,
            "result": None
        }

    # --------------------------------------------------------
    # DATA QUESTION
    # --------------------------------------------------------

    plan = create_analysis_plan(
        question,
        df
    )

    result = execute_plan(
        plan,
        df
    )

    answer = generate_final_answer(
        question,
        plan,
        result
    )

    return {
        "type": "data",
        "answer": answer,
        "plan": plan,
        "result": result
    }


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

def understand_question(question, df):
    """
    Compatible with the older app.py.
    """

    return create_analysis_plan(
        question,
        df
    )


def execute_analysis(plan, df):
    """
    Compatible with the older app.py.
    """

    return execute_plan(
        plan,
        df
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("OLLAMA CHATBOT TEST")
    print("=" * 60)

    try:

        answer = general_chat(
            "Hello! How can you help me?"
        )

        print()
        print("AI:")
        print(answer)

        print()
        print("Ollama connection is working.")

    except Exception as e:

        print()
        print("ERROR:")
        print(e)