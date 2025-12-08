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
from sqlglot import exp, parse_one

logger = logging.getLogger(__name__)


class AllPushdownOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):
    def __init__(self, child_operator):
        self.child_operator = child_operator


    def get_where_columns_qualified(self, sql: str, dialect: str = "duckdb") -> Set[str]:
        where = parse_one(sql, dialect=dialect).find(exp.Where)
        return set(f"{col.table or ''}.{col.name}" for col in where.find_all(exp.Column))

    def get_existing_select_columns_qualified(self, sql: str, dialect: str = "duckdb") -> Set[str]:
        select = parse_one(sql, dialect=dialect).find(exp.Select)

        if not select:
            return set()

        return set(
            f"{col.table}.{col.name}" if col.table else col.name
            for expression in select.expressions
            for col in expression.find_all(exp.Column))

    def add_columns_to_select(self, parsed: exp.Expression, new_columns: Set[str]) -> None:
        if not new_columns:
            return

        parsed.select(*[exp.to_column(c) for c in new_columns], append=True, copy=False)

    def remove_where_clause(self, parsed: exp.Expression) -> exp.Expression:
        return parsed.transform(lambda node: None if isinstance(node, exp.Where) else node)

    def add_where_columns_to_select(self, sql: str, dialect: str = "duckdb") -> Tuple[str, str]:
        """
        Add WHERE clause columns to SELECT with full qualification and optionally remove WHERE.

        Returns:
            Modified SQL query with fully qualified column names
        """
        parsed = parse_one(sql, dialect=dialect)

        where_columns = self.get_where_columns_qualified(sql, dialect)
        existing_columns = self.get_existing_select_columns_qualified(sql, dialect)
        self.add_columns_to_select(parsed, where_columns - existing_columns)
        parsed = self.remove_where_clause(parsed)
        where_node = parse_one(sql, dialect=dialect).find(exp.Where)
        return parsed.sql(dialect=dialect), where_node.sql(dialect=dialect) if where_node else ""

    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[BaseModel], int]:
        original_sql = query_request.query

        logger.info("original query: %s", original_sql)
        original_sql = self.replace_aliases(original_sql)
        # original_sql = qualify_sql_columns(original_sql)
        # original_sql = self.remove_aliases(original_sql)

        #original_sql = self.transform_query_to_fuzzy(connection, original_sql)

        logger.info("original query without aliases: %s", original_sql)

        #purged_sql, where_condition = self.add_where_columns_to_select(original_sql, dialect="duckdb")

        #logger.info("purged sql: %s\n\n where conditions: %s", purged_sql, where_condition)

        llm_results, tokens = self.child_operator.execute(connection, query_request.model_copy(update={'query': original_sql}))

        return llm_results, tokens

        # result = connection.execute(original_sql).fetchall()
        # columns = [desc[0] for desc in connection.description]
        # result_dicts = [dict(zip(columns, row)) for row in result]
        #
        # result_model = self.create_shallow_result_model(
        #     self.extract_schema_from_sql(connection, original_sql, query_request.creational_queries)
        # )
        # return result_model(results=result_dicts).results, tokens

