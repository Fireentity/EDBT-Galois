import sqlglot
import sqlglot.expressions as exp


def get_all_columns(sql_query: str) -> set:
    """
    Extract all column names referenced in a SQL query.

    Args:
        sql_query: A SQL query string

    Returns:
        A set of all column names mentioned in the query
    """
    try:
        parsed = sqlglot.parse_one(sql_query)
        columns = set()

        # Find all Column expressions in the entire query tree
        for column in parsed.find_all(exp.Column):
            # Get the column name without table prefix
            columns.add(column.name)

        return columns
    except Exception as e:
        raise ValueError(f"Failed to parse SQL query: {e}")


def extract_base_query(sql_query: str) -> str:
    """
    Extract a base query without WHERE, HAVING, ORDER BY, or LIMIT clauses,
    but including all columns referenced anywhere in the original query.

    Args:
        sql_query: A SQL query string

    Returns:
        A SQL string with the base query containing all referenced columns
    """
    try:
        # Get all columns using the existing method
        columns = get_all_columns(sql_query)

        # Parse the query
        parsed = sqlglot.parse_one(sql_query)

        # Remove filter and ordering clauses
        if isinstance(parsed, exp.Select):
            # Remove WHERE, HAVING, ORDER BY, LIMIT, OFFSET
            parsed.args.pop('where', None)
            parsed.args.pop('having', None)
            parsed.args.pop('order', None)
            parsed.args.pop('limit', None)
            parsed.args.pop('offset', None)

            # Replace SELECT clause with all referenced columns
            parsed.args['expressions'] = []

            # Add all columns
            for col in sorted(columns):  # sorted for deterministic output
                parsed.select(exp.column(col), append=True, copy=False)

        return parsed.sql()

    except Exception as e:
        raise ValueError(f"Failed to parse or transform SQL query: {e}")
