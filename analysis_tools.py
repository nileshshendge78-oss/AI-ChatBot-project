import pandas as pd
import numpy as np


# ============================================================
# DATASET PROFILE
# ============================================================

def profile_dataset(df):

    profile = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_details": []
    }

    for column in df.columns:

        series = df[column]

        information = {
            "name": column,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique_values": int(series.nunique()),
        }

        # Numeric information
        if pd.api.types.is_numeric_dtype(series):

            information["type"] = "numeric"

            information["min"] = safe_number(
                series.min()
            )

            information["max"] = safe_number(
                series.max()
            )

            information["mean"] = safe_number(
                series.mean()
            )

            information["sum"] = safe_number(
                series.sum()
            )

        # Date detection
        elif is_date_column(series):

            information["type"] = "date"

            converted = pd.to_datetime(
                series,
                errors="coerce",
                dayfirst=True
            )

            information["min"] = (
                converted.min().strftime("%Y-%m-%d")
                if converted.notna().any()
                else None
            )

            information["max"] = (
                converted.max().strftime("%Y-%m-%d")
                if converted.notna().any()
                else None
            )

        else:

            information["type"] = "categorical"

            # Give AI examples of values
            values = (
                series.dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            information["sample_values"] = values[:10]

        profile["column_details"].append(
            information
        )

    return profile


# ============================================================
# SAFE NUMBER
# ============================================================

def safe_number(value):

    if pd.isna(value):

        return None

    if isinstance(
        value,
        (np.integer, np.int64)
    ):

        return int(value)

    if isinstance(
        value,
        (np.floating, np.float64)
    ):

        return float(value)

    return value


# ============================================================
# DATE DETECTION
# ============================================================

def is_date_column(series):

    if pd.api.types.is_datetime64_any_dtype(series):

        return True

    if not (
        series.dtype == "object"
        or pd.api.types.is_string_dtype(series)
    ):

        return False

    sample = (
        series
        .dropna()
        .astype(str)
        .head(100)
    )

    if len(sample) == 0:

        return False

    converted = pd.to_datetime(
        sample,
        errors="coerce",
        dayfirst=True
    )

    return converted.notna().mean() >= 0.7


# ============================================================
# APPLY FILTERS
# ============================================================

def apply_filters(df, filters):

    result = df.copy()

    if not filters:

        return result


    for filter_item in filters:

        column = filter_item.get(
            "column"
        )

        operator = filter_item.get(
            "operator"
        )

        value = filter_item.get(
            "value"
        )


        if column not in result.columns:

            raise ValueError(
                f"Filter column '{column}' does not exist."
            )


        series = result[column]


        # ----------------------------------------------------
        # EQUAL
        # ----------------------------------------------------

        if operator == "equals":

            result = result[
                series.astype(str).str.lower()
                == str(value).lower()
            ]


        # ----------------------------------------------------
        # NOT EQUAL
        # ----------------------------------------------------

        elif operator == "not_equals":

            result = result[
                series.astype(str).str.lower()
                != str(value).lower()
            ]


        # ----------------------------------------------------
        # CONTAINS
        # ----------------------------------------------------

        elif operator == "contains":

            result = result[
                series.astype(str)
                .str.contains(
                    str(value),
                    case=False,
                    na=False
                )
            ]


        # ----------------------------------------------------
        # GREATER THAN
        # ----------------------------------------------------

        elif operator == "greater_than":

            result = result[
                pd.to_numeric(
                    series,
                    errors="coerce"
                ) > float(value)
            ]


        # ----------------------------------------------------
        # LESS THAN
        # ----------------------------------------------------

        elif operator == "less_than":

            result = result[
                pd.to_numeric(
                    series,
                    errors="coerce"
                ) < float(value)
            ]


        # ----------------------------------------------------
        # GREATER OR EQUAL
        # ----------------------------------------------------

        elif operator == "greater_equal":

            result = result[
                pd.to_numeric(
                    series,
                    errors="coerce"
                ) >= float(value)
            ]


        # ----------------------------------------------------
        # LESS OR EQUAL
        # ----------------------------------------------------

        elif operator == "less_equal":

            result = result[
                pd.to_numeric(
                    series,
                    errors="coerce"
                ) <= float(value)
            ]


        # ----------------------------------------------------
        # DATE FILTER
        # ----------------------------------------------------

        elif operator == "date_after":

            dates = pd.to_datetime(
                series,
                errors="coerce",
                dayfirst=True
            )

            result = result[
                dates >= pd.to_datetime(value)
            ]


        elif operator == "date_before":

            dates = pd.to_datetime(
                series,
                errors="coerce",
                dayfirst=True
            )

            result = result[
                dates <= pd.to_datetime(value)
            ]


        else:

            raise ValueError(
                f"Unsupported filter operator: {operator}"
            )


    return result


# ============================================================
# BASIC AGGREGATIONS
# ============================================================

def calculate_aggregation(
    df,
    operation,
    column
):

    if column not in df.columns:

        raise ValueError(
            f"Column '{column}' does not exist."
        )


    series = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()


    if operation == "sum":

        return series.sum()


    if operation == "average":

        return series.mean()


    if operation == "minimum":

        return series.min()


    if operation == "maximum":

        return series.max()


    if operation == "count":

        return series.count()


    if operation == "median":

        return series.median()


    if operation == "std":

        return series.std()


    raise ValueError(
        f"Unsupported aggregation: {operation}"
    )


# ============================================================
# GROUP ANALYSIS
# ============================================================

def grouped_analysis(
    df,
    group_column,
    value_column,
    aggregation="sum",
    descending=True,
    limit=None
):

    if group_column not in df.columns:

        raise ValueError(
            f"Column '{group_column}' does not exist."
        )


    if value_column not in df.columns:

        raise ValueError(
            f"Column '{value_column}' does not exist."
        )


    temp = df.copy()

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce"
    )


    if aggregation == "sum":

        result = (
            temp.groupby(group_column)[value_column]
            .sum()
            .reset_index()
        )


    elif aggregation == "average":

        result = (
            temp.groupby(group_column)[value_column]
            .mean()
            .reset_index()
        )


    elif aggregation == "count":

        result = (
            temp.groupby(group_column)[value_column]
            .count()
            .reset_index()
        )


    elif aggregation == "minimum":

        result = (
            temp.groupby(group_column)[value_column]
            .min()
            .reset_index()
        )


    elif aggregation == "maximum":

        result = (
            temp.groupby(group_column)[value_column]
            .max()
            .reset_index()
        )


    else:

        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )


    result = result.sort_values(
        value_column,
        ascending=not descending
    )


    if limit:

        result = result.head(
            int(limit)
        )


    return result


# ============================================================
# DATE GROUPING
# ============================================================

def date_analysis(
    df,
    date_column,
    value_column,
    period="month",
    aggregation="sum"
):

    if date_column not in df.columns:

        raise ValueError(
            f"Date column '{date_column}' does not exist."
        )


    if value_column not in df.columns:

        raise ValueError(
            f"Value column '{value_column}' does not exist."
        )


    temp = df.copy()


    temp[date_column] = pd.to_datetime(
        temp[date_column],
        errors="coerce",
        dayfirst=True
    )


    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce"
    )


    temp = temp.dropna(
        subset=[
            date_column,
            value_column
        ]
    )


    # --------------------------------------------------------
    # PERIOD
    # --------------------------------------------------------

    if period == "day":

        temp["Period"] = (
            temp[date_column]
            .dt.date
            .astype(str)
        )


    elif period == "week":

        temp["Period"] = (
            temp[date_column]
            .dt.to_period("W")
            .astype(str)
        )


    elif period == "month":

        temp["Period"] = (
            temp[date_column]
            .dt.to_period("M")
            .astype(str)
        )


    elif period == "quarter":

        temp["Period"] = (
            temp[date_column]
            .dt.to_period("Q")
            .astype(str)
        )


    elif period == "year":

        temp["Period"] = (
            temp[date_column]
            .dt.to_period("Y")
            .astype(str)
        )


    else:

        raise ValueError(
            f"Unsupported period: {period}"
        )


    # --------------------------------------------------------
    # AGGREGATION
    # --------------------------------------------------------

    if aggregation == "sum":

        result = (
            temp.groupby("Period")[value_column]
            .sum()
            .reset_index()
        )


    elif aggregation == "average":

        result = (
            temp.groupby("Period")[value_column]
            .mean()
            .reset_index()
        )


    elif aggregation == "count":

        result = (
            temp.groupby("Period")[value_column]
            .count()
            .reset_index()
        )


    else:

        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )


    return result.sort_values(
        "Period"
    )


# ============================================================
# TOP / BOTTOM
# ============================================================

def top_bottom(
    df,
    group_column,
    value_column,
    aggregation="sum",
    limit=5,
    top=True
):

    result = grouped_analysis(
        df,
        group_column,
        value_column,
        aggregation=aggregation,
        descending=top,
        limit=limit
    )

    return result


# ============================================================
# CORRELATION
# ============================================================

def calculate_correlation(
    df,
    column1,
    column2
):

    x = pd.to_numeric(
        df[column1],
        errors="coerce"
    )

    y = pd.to_numeric(
        df[column2],
        errors="coerce"
    )


    data = pd.DataFrame({
        "x": x,
        "y": y
    }).dropna()


    if len(data) < 2:

        raise ValueError(
            "Not enough data for correlation."
        )


    return data["x"].corr(
        data["y"]
    )


# ============================================================
# RAW DATA
# ============================================================

def get_filtered_data(
    df,
    filters=None,
    limit=100
):

    result = apply_filters(
        df,
        filters
    )

    return result.head(
        int(limit)
    )