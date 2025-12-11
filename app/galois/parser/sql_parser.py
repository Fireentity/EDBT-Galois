import logging
from typing import Set
from rapidfuzz import fuzz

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


def _remove_table_aliases(sql_query: str) -> str:
    """
    Remove only table aliases from an SQL query:
    - Replace table aliases in column references with full table names
    - Remove table alias definitions from FROM and JOIN clauses
    - Keep all column aliases (AS count, AS director_age, etc.) unchanged

    Args:
        sql_query: The SQL query string to process

    Returns:
        SQL query with table aliases removed but column aliases preserved
    """
    # Parse the query
    expression = sqlglot.parse_one(sql_query, dialect="duckdb")

    # Build a mapping of table aliases to full table names
    table_aliases = {}
    for table in expression.find_all(exp.Table):
        if table.alias:
            table_aliases[table.alias] = table.name

    # Replace table aliases in all column references
    for column in expression.find_all(exp.Column):
        if column.table and column.table in table_aliases:
            column.set("table", exp.to_identifier(table_aliases[column.table]))

    # Remove table alias definitions from FROM and JOIN clauses
    for table in expression.find_all(exp.Table):
        if table.alias:
            table.set("alias", None)

    # Generate the cleaned SQL (column aliases remain intact)
    return expression.sql(dialect="duckdb", pretty=False)


def remove_aliases(sql_query: str) -> str:
    """
    Remove aliases from an SQL query:
    - Replace table aliases with full table names
    - Remove column aliases from SELECT
    - Replace alias references everywhere (ORDER BY, GROUP BY, HAVING, etc.)
      with original expressions

    Args:
        sql_query: The SQL query string to process

    Returns:
        Cleaned SQL query without aliases
    """
    sql_query = _remove_table_aliases(sql_query)

    # Parse the query
    expression = sqlglot.parse_one(sql_query, dialect="duckdb")

    # Step 1: Build a mapping of table aliases to full table names
    table_aliases = {}
    for table in expression.find_all(exp.Table):
        if table.alias:
            table_aliases[table.alias] = table.name

    # Step 2: Build a mapping of column aliases to their original expressions
    column_alias_map = {}
    if isinstance(expression, exp.Select):
        for select_expr in expression.selects:
            if isinstance(select_expr, exp.Alias):
                # Store the original expression mapped to the alias name
                column_alias_map[select_expr.alias] = select_expr.this.copy()

    # Step 3: Replace table aliases in column references throughout the entire AST
    for column in expression.find_all(exp.Column):
        if column.table and column.table in table_aliases:
            column.set("table", exp.to_identifier(table_aliases[column.table]))

    # Step 4: Replace column alias references with original expressions
    # This handles ORDER BY, GROUP BY, HAVING, and any other clause
    def replace_alias_references(node):
        if isinstance(node, exp.Column):
            # Check if this column reference is actually an alias reference
            # (no table qualifier and matches an alias name)
            if not node.table and node.name in column_alias_map:
                # Replace with the original expression
                return column_alias_map[node.name].copy()
        return node

    expression = expression.transform(replace_alias_references)

    # Step 5: Remove column aliases from SELECT clause
    if isinstance(expression, exp.Select):
        new_selects = []
        for select_expr in expression.selects:
            if isinstance(select_expr, exp.Alias):
                # Keep the expression but remove the alias
                new_selects.append(select_expr.this)
            else:
                new_selects.append(select_expr)
        expression.set("expressions", new_selects)

    # Step 6: Remove table aliases from FROM and JOIN clauses
    for table in expression.find_all(exp.Table):
        if table.alias:
            table.set("alias", None)

    # Generate the cleaned SQL
    return expression.sql(dialect="duckdb")


def get_where_columns_qualified(sql: str, dialect: str = "duckdb") -> Set[str]:
    where = sqlglot.parse_one(sql, dialect=dialect).find(exp.Where)
    if not where:
        return set()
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

def register_fuzzy_functions(conn):
    """Register fuzzy matching UDFs in DuckDB."""

    def fuzzy_token_set_ratio(s1: str, s2: str) -> float:
        if s1 is None or s2 is None:
            return 0.0
        logging.info(f"CHECKING: {s1}, {s2}: {fuzz.token_set_ratio(s1.lower(), s2.lower())/100}")
        return fuzz.token_set_ratio(s1.lower(), s2.lower())/100

    conn.create_function(
        "fuzzy_token_set_ratio",
        fuzzy_token_set_ratio,
        [str, str],
        float,
        null_handling="special"
    )


def _transform_join_condition(node):
    """
    Transform EQ nodes in JOIN ON clauses to fuzzy comparisons.
    For now, handles string-to-string column comparisons in JOINs.
    """
    if not isinstance(node, exp.EQ):
        return node

    left = node.this
    right = node.expression

    # Check if both sides are columns (JOIN condition pattern: table1.col = table2.col)
    if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
        return node

    # For now, we assume both are strings (you can add type checking later if needed)
    # Create fuzzy comparison: fuzzy_token_set_ratio(left, right) >= 0.8
    fuzzy_func = exp.Anonymous(
        this="fuzzy_token_set_ratio",
        expressions=[left.copy(), right.copy()]
    )

    threshold_literal = exp.Literal.number(0.8)

    return exp.GTE(this=fuzzy_func, expression=threshold_literal)


def _replace_join_equality_to_fuzzy(sql_statement: str) -> str:
    """
    Parse SQL and replace equality comparisons in JOIN ON clauses with fuzzy matching.
    Handles both explicit JOIN and implicit joins.
    """
    parsed = sqlglot.parse_one(sql_statement)

    # Find all JOIN nodes
    for join in parsed.find_all(exp.Join):
        if join.args.get("on"):
            # Transform the ON condition
            join.args["on"] = join.args["on"].transform(_transform_join_condition)

    return parsed.sql()


def _transform_condition_unified(node):
    """
    Unified transformation that handles both literal comparisons and column-to-column comparisons.
    This combines the logic for WHERE clauses and JOIN clauses.
    """
    if not isinstance(node, exp.EQ):
        return node

    left = node.this
    right = node.expression

    # Case 1: Column compared to string literal (existing WHERE clause logic)
    if isinstance(right, exp.Literal) and right.is_string:
        fuzzy_func = exp.Anonymous(
            this="fuzzy_token_set_ratio",
            expressions=[left.copy(), right.copy()]
        )
        threshold_literal = exp.Literal.number(0.8)
        return exp.GTE(this=fuzzy_func, expression=threshold_literal)

    # Case 2: Column compared to column (JOIN condition for strings)
    # For now, we assume these are string comparisons
    if isinstance(left, exp.Column) and isinstance(right, exp.Column):
        fuzzy_func = exp.Anonymous(
            this="fuzzy_token_set_ratio",
            expressions=[left.copy(), right.copy()]
        )
        threshold_literal = exp.Literal.number(0.8)
        return exp.GTE(this=fuzzy_func, expression=threshold_literal)

    return node


def _replace_all_equality_to_fuzzy(sql_statement: str) -> str:
    """
    Parse SQL and replace all equality comparisons (both WHERE and JOIN) with fuzzy matching.
    Handles nested conditions (AND, OR, NOT) and JOIN ON clauses.
    """
    parsed = sqlglot.parse_one(sql_statement)

    # Apply transformation to the entire tree
    # This will catch both WHERE conditions and JOIN ON conditions
    parsed = parsed.transform(_transform_condition_unified)

    return parsed.sql()


def transform_query_to_fuzzy(original_sql: str) -> str:
    """
    Transform query to use fuzzy matching for both WHERE and JOIN conditions.
    - Numeric equality -> range comparison
    - String equality -> fuzzy string matching (for both literals and column-to-column)
    """
    # First apply numeric range transformation
    original_sql = transform_numeric_equality_to_range(original_sql, delta=0.1)

    # Then apply unified fuzzy transformation (handles both WHERE and JOIN)
    return _replace_all_equality_to_fuzzy(original_sql)


def transform_numeric_equality_to_range(sql: str, delta: float = 0.1) -> str:
    """
    Transform numeric equality comparisons in WHERE clause to range comparisons.
    e.g. 'column = 100' becomes 'column BETWEEN 90 AND 110' for delta=0.1 (10%).
    """
    parsed = sqlglot.parse_one(sql)

    for node in parsed.find_all(exp.EQ):
        left, right = node.left, node.right
        column, literal = (left, right) if isinstance(right, exp.Literal) else (right, left)

        # Only process if we have a column, literal, and it's numeric [web:11]
        if isinstance(column, exp.Column) and isinstance(literal, exp.Literal) and literal.is_number:
            value = float(literal.this)
            threshold = abs(value * delta)

            node.replace(exp.Between(
                this=column.copy(),
                low=exp.Literal.number(value - threshold),
                high=exp.Literal.number(value + threshold)
            ))

    return parsed.sql()

def extract_tables_and_columns(sql_statement):
    """Extract tables and their used columns from a SQL query."""
    parsed = sqlglot.parse_one(sql_statement)
    qualified = qualify(parsed, infer_schema=True, validate_qualify_columns=False)
    table_columns = {}

    for column in qualified.find_all(exp.Column):
        table_ref = column.table
        column_name = column.name

        if not table_ref:
            continue

        if table_ref not in table_columns:
            table_columns[table_ref] = []

        if column_name not in table_columns[table_ref]:
            table_columns[table_ref].append(column_name)

    return table_columns

def extract_table_aliases(sql_statement):
    """Extract table names and their aliases."""
    parsed = sqlglot.parse_one(sql_statement)
    alias_to_table = {}

    for table in parsed.find_all(exp.Table):
        table_name = table.name
        alias = table.alias_or_name
        alias_to_table[alias] = table_name

    return alias_to_table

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
        return []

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
