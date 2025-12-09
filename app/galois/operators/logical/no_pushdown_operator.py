import uuid
from typing import Set, Tuple, List, Optional

import duckdb
import sqlglot
from pydantic import BaseModel
import logging

from galois.parser.sql_parser import qualify_sql_columns
from galois.operators.mixin.sql_manipulator_mixin import SQLManipulatorMixin
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from galois.parser.sql_parser import get_where_columns_qualified
from galois.parser.sql_parser import get_existing_select_columns_qualified
from galois.parser.sql_parser import add_columns_to_select
from sqlglot import exp, parse_one

from galois.parser.sql_parser import remove_where_clause

logger = logging.getLogger(__name__)


class NoPushdownOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):
    def __init__(self, child_operator):
        self.child_operator = child_operator

    def add_where_columns_to_select(self, sql: str, dialect: str = "duckdb") -> Tuple[str, str]:
        """
        Add WHERE clause columns to SELECT with full qualification and optionally remove WHERE.

        Returns:
            Modified SQL query with fully qualified column names
        """
        parsed = parse_one(sql, dialect=dialect)

        where_columns = get_where_columns_qualified(sql, dialect)
        existing_columns = get_existing_select_columns_qualified(sql, dialect)
        add_columns_to_select(parsed, where_columns - existing_columns)
        parsed = remove_where_clause(parsed)
        where_node = parse_one(sql, dialect=dialect).find(exp.Where)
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

        result = connection.execute(original_sql).fetchall()
        columns = [desc[0] for desc in connection.description]
        result_dicts = [dict(zip(columns, row)) for row in result]

        result_model = self.create_shallow_result_model(
            self.extract_schema_from_sql(original_sql, query_request.creational_queries)
        )
        return result_model(results=result_dicts).results, tokens
