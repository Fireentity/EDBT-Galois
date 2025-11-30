import sqlglot
from rapidfuzz import fuzz
from sqlglot import exp
import logging

logger = logging.getLogger(__name__)


class FuzzyMatcherMixin:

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

    def transform_query_to_fuzzy(self, sql_statement):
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
