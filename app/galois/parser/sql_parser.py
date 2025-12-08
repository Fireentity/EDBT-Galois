import sqlglot
import sqlglot.expressions as exp


def qualify_sql_columns(sql_query: str, schema: dict = None) -> str:
    """
    Parses a SQL query and qualifies all column names with their table names.

    Args:
        sql_query (str): The raw SQL query.
        schema (dict): Optional schema definition to help resolve ambiguities
                       (required if using JOINs).

    Returns:
        str: The SQL query with fully qualified column names.
    """
    # 1. Parse the raw string into a generic SQLGlot expression
    expression = sqlglot.parse_one(sql_query)

    # 2. Run the optimizer rule to qualify columns
    # If no schema is provided, sqlglot infers the table if only one exists.
    qualified_expression = qualify_columns(expression, schema=schema)

    # 3. Convert the expression back to a SQL string
    return qualified_expression.sql()



def get_all_columns(sql_query: str) -> set:
    """
    Extract all column names referenced in a SQL query.

    Args:
        sql_query: A SQL query string

    Returns:
        A set of all column names mentioned in the query
    """
    parsed = sqlglot.parse_one(sql_query)
    columns = set()

    # Find all Column expressions in the entire query tree
    for column in parsed.find_all(exp.Column):
        # Get the column name without table prefix
        columns.add(column.name)

    return columns


def extract_base_query(sql_query: str) -> str:
    """
    Extract a base query without WHERE, HAVING, ORDER BY, or LIMIT clauses,
    but including all columns referenced anywhere in the original query.

    Args:
        sql_query: A SQL query string

    Returns:
        A SQL string with the base query containing all referenced columns
    """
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

