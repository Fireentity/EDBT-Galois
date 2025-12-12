import logging
from typing import Tuple, List, Optional, Dict

from galois.operators.mixin import (
    SQLToJSONSchemaMixin,
    SQLSelectionMixin,
    SQLFuzzyMixin,
)
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from sqlglot import exp, parse_one

logger = logging.getLogger(__name__)


class NoPushdownOperator(Operator, SQLToJSONSchemaMixin, SQLSelectionMixin, SQLFuzzyMixin):
    def __init__(self, child_operator):
        self.child_operator = child_operator

    def add_where_columns_to_select(self, sql: str, dialect: str = "duckdb") -> Tuple[str, str]:
        parsed = parse_one(sql, dialect=dialect)
        where_node = parsed.find(exp.Where)

        where_columns = self.get_where_columns_qualified(sql, dialect)
        existing_columns = self.get_existing_select_columns_qualified(sql, dialect)
        columns_to_add = where_columns - existing_columns

        self.add_columns_to_select(parsed, columns_to_add)
        parsed = self.remove_where_clause(parsed)

        # Add GROUP BY if we have aggregates and added columns
        if not columns_to_add:
            return parsed.sql(dialect=dialect), where_node.sql(dialect=dialect) if where_node else ""

        if not parsed.find(exp.AggFunc):
            return parsed.sql(dialect=dialect), where_node.sql(dialect=dialect) if where_node else ""

        # Collect non-aggregate columns from SELECT
        non_agg_cols = []
        for select_expr in parsed.expressions:
            for col in select_expr.find_all(exp.Column):
                if col.find_ancestor(exp.AggFunc):
                    continue
                non_agg_cols.append(col.copy())

        if non_agg_cols:
            parsed = parsed.group_by(*non_agg_cols, copy=False)

        return parsed.sql(dialect=dialect), where_node.sql(dialect=dialect) if where_node else ""

    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[Dict], int]:
        original_sql = query_request.query
        purged_sql, where_condition = self.add_where_columns_to_select(original_sql, dialect="duckdb")
        logger.info("purged sql: %s\n\n where conditions: %s", purged_sql, where_condition)
        llm_results, tokens = self.child_operator.execute(connection,
                                                          query_request.model_copy(update={'query': purged_sql}))
        logging.info(f"fuzzy query: {self.transform_query_to_fuzzy(original_sql)}")
        result = connection.execute(self.transform_query_to_fuzzy(original_sql)).fetchall()
        columns = [desc[0] for desc in connection.description]
        result_dicts = [dict(zip(columns, row)) for row in result]
        return result_dicts, tokens
