from typing import Set, List, Tuple, Optional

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


def extract_and_conditions(sql_query: str, dialect: Optional[str] = "duckdb") -> List[exp.Expression]:
    """
    Extract individual condition atoms from WHERE clause separated by ANDs.

    Args:
        sql_query: SQL query string
        dialect: SQL dialect

    Returns:
        list of condition expressions
    """
    # Parse the SQL query
    ast = sqlglot.parse_one(sql_query, dialect=dialect)

    # Find the WHERE clause
    where = ast.find(exp.Where)

    if not where:
        return ast, []

    # Get the condition expression (the root of WHERE)
    condition = where.this

    # Recursively extract AND-separated conditions
    def flatten_ands(node: exp.Expression) -> List[exp.Expression]:
        """Recursively flatten AND nodes to get atomic conditions."""
        if isinstance(node, exp.And):
            # If it's an AND, recursively flatten both sides
            left_conditions = flatten_ands(node.left)
            right_conditions = flatten_ands(node.right)
            return left_conditions + right_conditions
        else:
            # It's an atomic condition (not an AND)
            return [node]

    conditions = flatten_ands(condition)

    return conditions


def rebuild_query_with_conditions(sql_query: str, selected_conditions: List[exp.Expression],
                                  dialect: Optional[str] = "duckdb") -> str:
    """
    Remove all WHERE conditions and add back only selected ones.

    Args:
        sql_query:
        selected_conditions: List of condition nodes to add back
        dialect

    Returns:
        Modified SQL query string
    """
    # Remove the WHERE clause entirely
    ast = sqlglot.parse_one(sql_query, dialect=dialect)
    where_clause = ast.find(exp.Where)
    if where_clause:
        # Remove WHERE from the query
        ast.set("where", None)

    # If no conditions selected, return query without WHERE
    if not selected_conditions:
        return ast.sql()

    # Rebuild WHERE clause with selected conditions
    # Combine conditions with AND
    if len(selected_conditions) == 1:
        new_condition = selected_conditions[0].copy()
    else:
        # Chain multiple conditions with AND
        new_condition = selected_conditions[0].copy()
        for cond in selected_conditions[1:]:
            new_condition = exp.And(this=new_condition, expression=cond.copy())

    # Add the new WHERE clause
    ast.set("where", exp.Where(this=new_condition))

    return ast.sql()
