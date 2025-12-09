from typing import Set

import sqlglot
import sqlglot.expressions as exp
from sqlglot.optimizer.qualify import qualify


def add_columns_to_select(parsed: exp.Expression, new_columns: Set[str]) -> None:
    if not new_columns:
        return

    parsed.select(*[exp.to_column(c) for c in new_columns], append=True, copy=False)


def remove_where_clause(parsed: exp.Expression) -> exp.Expression:
    return parsed.transform(lambda node: None if isinstance(node, exp.Where) else node)


def remove_aliases(sql_query: str) -> str:
    """
    Replaces table aliases with actual table names in the query.
    e.g. 'SELECT t1.col FROM table AS t1' -> 'SELECT table.col FROM table'
    """
    expression = sqlglot.parse_one(sql_query)
    alias_map = {}

    # 1. Map aliases to table names and strip aliases from FROM/JOINs
    for table in expression.find_all(exp.Table):
        if table.alias:
            alias_map[table.alias] = table.name
            table.set("alias", None)

    # 2. Replace aliases in columns with actual table names
    for col in expression.find_all(exp.Column):
        if col.table in alias_map:
            col.set("table", alias_map[col.table])

    expression = expression.transform(
        lambda node: node.this if isinstance(node, exp.Alias) else node
    )

    return expression.sql()


def get_where_columns_qualified(sql: str, dialect: str = "duckdb") -> Set[str]:
    where = sqlglot.parse_one(sql, dialect=dialect).find(exp.Where)
    return set(f"{col.table or ''}.{col.name}" for col in where.find_all(exp.Column))

def get_existing_select_columns_qualified(sql: str, dialect: str = "duckdb") -> Set[str]:
    select = sqlglot.parse_one(sql, dialect=dialect).find(exp.Select)

    if not select:
        return set()

    return set(
        f"{col.table}.{col.name}" if col.table else col.name
        for expression in select.expressions
        for col in expression.find_all(exp.Column))


def qualify_sql_columns(sql_query: str, schema: dict) -> str:
    return qualify(sqlglot.parse_one(sql_query), schema=schema, quote_identifiers=False).sql()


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

