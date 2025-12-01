from typing import Tuple, List, Optional

import sqlglot
from pydantic import BaseModel
from sqlglot import exp
from rapidfuzz import fuzz

from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest


class FuzzyMatcherOperator(Operator):

    def __init__(self, user_prompt: str, system_prompt: str, child_operator: Operator,
                 fuzzy_threshold: float = 80.0):
        self.child_operator = child_operator
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt
        self.fuzzy_threshold = fuzzy_threshold

    def register_fuzzy_functions(self, conn):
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

    def transform_condition(self, node):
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

        parsed = parsed.transform(self.transform_condition)

        return parsed.sql()

    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[BaseModel], int]:
        original_sql = query_request.query
        self.register_fuzzy_functions(connection)
        final_sql = self.transform_query_to_fuzzy(original_sql)
        return self.child_operator.execute(connection, final_sql)
