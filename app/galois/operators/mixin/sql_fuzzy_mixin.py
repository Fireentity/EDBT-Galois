import logging
from typing import Optional

import sqlglot
import sqlglot.expressions as exp
from rapidfuzz import fuzz


class SQLFuzzyMixin:
    @staticmethod
    def register_fuzzy_functions(conn):
        """Register fuzzy matching UDFs in DuckDB."""

        def fuzzy_token_set_ratio(s1: Optional[str], s2: Optional[str]) -> float:
            if s1 is None or s2 is None:
                return 0.0
            logging.info(
                f"CHECKING: {s1}, {s2}: {fuzz.token_set_ratio(s1.lower(), s2.lower())/100}"
            )
            return fuzz.token_set_ratio(s1.lower(), s2.lower()) / 100

        conn.create_function(
            "fuzzy_token_set_ratio",
            fuzzy_token_set_ratio,
            return_type="DOUBLE",
            parameters=["VARCHAR", "VARCHAR"],
        )

    @staticmethod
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

    @staticmethod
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
                join.args["on"] = join.args["on"].transform(SQLFuzzyMixin._transform_join_condition)

        return parsed.sql()

    @staticmethod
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

    @staticmethod
    def _replace_all_equality_to_fuzzy(sql_statement: str) -> str:
        """
        Parse SQL and replace all equality comparisons (both WHERE and JOIN) with fuzzy matching.
        Handles nested conditions (AND, OR, NOT) and JOIN ON clauses.
        """
        parsed = sqlglot.parse_one(sql_statement)

        # Apply transformation to the entire tree
        # This will catch both WHERE conditions and JOIN ON conditions
        parsed = parsed.transform(SQLFuzzyMixin._transform_condition_unified)

        return parsed.sql()

    @staticmethod
    def transform_query_to_fuzzy(original_sql: str) -> str:
        """
        Transform query to use fuzzy matching for both WHERE and JOIN conditions.
        - Numeric equality -> range comparison
        - String equality -> fuzzy string matching (for both literals and column-to-column)
        """
        # First apply numeric range transformation
        original_sql = SQLFuzzyMixin.transform_numeric_equality_to_range(original_sql, delta=0.1)

        # Then apply unified fuzzy transformation (handles both WHERE and JOIN)
        return SQLFuzzyMixin._replace_all_equality_to_fuzzy(original_sql)

    @staticmethod
    def transform_numeric_equality_to_range(sql: str, delta: float = 0.1) -> str:
        """
        Transform numeric equality comparisons (col = 10) into ranges
        (col BETWEEN 9 AND 11) using the provided delta.
        """
        parsed = sqlglot.parse_one(sql, dialect="duckdb")

        def widen_numeric_eq(node: exp.Expression) -> exp.Expression:
            if isinstance(node, exp.EQ):
                left, right = node.left, node.right
                if isinstance(right, exp.Literal) and right.is_number:
                    value = float(right.this)
                    lower = exp.Literal.number(value - delta)
                    upper = exp.Literal.number(value + delta)
                    return exp.Between(this=left.copy(), low=lower, high=upper)
            return node

        parsed = parsed.transform(widen_numeric_eq)
        return parsed.sql(dialect="duckdb")
