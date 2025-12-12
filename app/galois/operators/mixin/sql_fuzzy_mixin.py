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
    def _transform_condition(node: exp.Expression) -> exp.Expression:
        # Replace string equality comparisons with fuzzy_token_set_ratio
        if isinstance(node, exp.EQ):
            left, right = node.left, node.right

            # Only apply to string-like constants or columns compared to string constants
            if isinstance(right, exp.Literal) and right.is_string:
                return exp.GT(
                    this=exp.Func(
                        this=exp.to_identifier("fuzzy_token_set_ratio"),
                        expressions=[left.copy(), right.copy()],
                    ),
                    expression=exp.Literal.number(0.7),
                )
        return node

    @staticmethod
    def _replace_equality_to_fuzzy(sql_statement: str) -> str:
        parsed = sqlglot.parse_one(sql_statement, dialect="duckdb")
        transformed = parsed.transform(SQLFuzzyMixin._transform_condition)
        return transformed.sql(dialect="duckdb")

    @staticmethod
    def transform_query_to_fuzzy(original_sql: str) -> str:
        # First widen numeric equalities, then apply fuzzy for strings
        original_sql = SQLFuzzyMixin.transform_numeric_equality_to_range(original_sql, delta=0.1)
        return SQLFuzzyMixin._replace_equality_to_fuzzy(original_sql)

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
