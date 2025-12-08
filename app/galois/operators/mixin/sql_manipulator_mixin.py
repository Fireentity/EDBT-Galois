import sqlglot
from sqlglot.optimizer.qualify import qualify
from sqlglot import exp
from rapidfuzz import fuzz



class SQLManipulatorMixin:

    def _register_fuzzy_functions(self, conn):
        """Register fuzzy matching UDFs in DuckDB."""

        def fuzzy_token_set_ratio(s1: str, s2: str) -> float:
            if s1 is None or s2 is None:
                return 0.0
            return fuzz.token_set_ratio(s1, s2)

        conn.create_function(
            "fuzzy_token_set_ratio",
            fuzzy_token_set_ratio,
            [str, str],
            float,
            null_handling="special"
        )

    def _transform_condition(self, node):
        """
        Recursively transform EQ nodes comparing columns to string literals.
        """
        if not isinstance(node, exp.EQ):
            return node

        left = node.this
        right = node.expression

        if not isinstance(right, exp.Literal):
            return node

        if not right.is_string:
            return node

        fuzzy_func = exp.Anonymous(
            this="fuzzy_token_set_ratio",
            expressions=[left.copy(), right.copy()]
        )

        threshold_literal = exp.Literal.number(0.8)

        return exp.GTE(this=fuzzy_func, expression=threshold_literal)

    def _replace_equality_to_fuzzy(self, sql_statement) -> str:
        """
        Parse SQL and replace all equality comparisons in WHERE clause with fuzzy matching.
        Handles nested conditions (AND, OR, NOT).
        """
        parsed = sqlglot.parse_one(sql_statement)

        where_clause = parsed.find(exp.Where)
        if not where_clause:
            return sql_statement

        parsed = parsed.transform(self._transform_condition)

        return parsed.sql()

    def transform_query_to_fuzzy(self, connection, original_sql) -> str:
        self._register_fuzzy_functions(connection)
        return self._replace_equality_to_fuzzy(original_sql)


    def extract_tables_and_columns(self, sql_statement):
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

    def extract_table_aliases(self, sql_statement):
        """Extract table names and their aliases."""
        parsed = sqlglot.parse_one(sql_statement)
        alias_to_table = {}

        for table in parsed.find_all(exp.Table):
            table_name = table.name
            alias = table.alias_or_name
            alias_to_table[alias] = table_name

        return alias_to_table

    def remove_aliases(self, sql_query: str) -> str:
        """
        Removes table aliases and column qualifiers from a SQL query.
        e.g. 'SELECT t1.col FROM table AS t1' -> 'SELECT col FROM table'
        """
        expression = sqlglot.parse_one(sql_query)

        # Remove 'AS alias' from tables
        for table in expression.find_all(exp.Table):
            table.set("alias", None)

        # Remove 'table.' prefix from columns
        for col in expression.find_all(exp.Column):
            col.set("table", None)

        return expression.sql()

    def replace_aliases(self, sql_query: str) -> str:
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

        return expression.sql()