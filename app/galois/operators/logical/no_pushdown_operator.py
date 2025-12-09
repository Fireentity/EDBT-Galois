import logging
from typing import Tuple, List, Optional

from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.parser.sql_parser import add_columns_to_select
from galois.parser.sql_parser import get_existing_select_columns_qualified
from galois.parser.sql_parser import get_where_columns_qualified
from galois.parser.sql_parser import qualify_sql_columns
from galois.parser.sql_parser import remove_where_clause
from galois.parser.sql_parser import transform_query_to_fuzzy
from galois.requests.query_request import QueryRequest
from pydantic import BaseModel
from sqlglot import exp, parse_one

logger = logging.getLogger(__name__)


class NoPushdownOperator(Operator, SQLToJSONSchemaMixin):
    def __init__(self, child_operator):
        self.child_operator = child_operator

    def add_where_columns_to_select(self, sql: str, dialect: str = "duckdb") -> Tuple[str, str]:
        parsed = parse_one(sql, dialect=dialect)
        where_node = parsed.find(exp.Where)

        where_columns = get_where_columns_qualified(sql, dialect)
        existing_columns = get_existing_select_columns_qualified(sql, dialect)
        columns_to_add = where_columns - existing_columns

        add_columns_to_select(parsed, columns_to_add)
        parsed = remove_where_clause(parsed)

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
                ) -> Tuple[List[BaseModel], int]:
        original_sql = query_request.query
        purged_sql, where_condition = self.add_where_columns_to_select(original_sql, dialect="duckdb")
        logger.info("purged sql: %s\n\n where conditions: %s", purged_sql, where_condition)
        llm_results, tokens = self.child_operator.execute(connection,
                                                          query_request.model_copy(update={'query': purged_sql}))
        logging.info(f"fuzzy query: {transform_query_to_fuzzy(original_sql)}")
        result = connection.execute(transform_query_to_fuzzy(original_sql)).fetchall()
        columns = [desc[0] for desc in connection.description]
        result_dicts = [dict(zip(columns, row)) for row in result]

        result_model = self.create_shallow_result_model(self.extract_schema_from_sql(connection, original_sql))
        logging.info(f"AAAAAAAAAAAAAAAAAAAAAAA{result_dicts}")
        return result_model(results=result_dicts).results, tokens
