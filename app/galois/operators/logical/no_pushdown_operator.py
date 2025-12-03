import uuid
from typing import Set, Tuple, List, Optional

import duckdb
import sqlglot
from pydantic import BaseModel
import logging

from galois.operators.mixin.sql_manipulator_mixin import SQLManipulatorMixin
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from sqlglot import exp, parse_one

logger = logging.getLogger(__name__)


class NoPushdownOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):
    def __init__(self, child_operator):
        self.child_operator = child_operator

    def get_where_columns_qualified(self, sql: str, dialect: str = "duckdb") -> Set[str]:
        where = parse_one(sql, dialect=dialect).find(exp.Where)
        return set(f"{col.table or ''}.{col.name}" for col in where.find_all(exp.Column))

    def get_existing_select_columns(self, sql: str, dialect: str = "duckdb") -> Set[str]:
        select = parse_one(sql, dialect=dialect).find(exp.Select)
        return set(f"{col.table or ''}.{col.name}" for col in select.find_all(exp.Column))

    def add_columns_to_select(self, parsed: exp.Expression, new_columns: Set[str]) -> None:
        if not new_columns:
            return

        parsed.select(*new_columns)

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
        existing_columns = self.get_existing_select_columns(sql, dialect)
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

        purged_sql, where_condition = self.add_where_columns_to_select(original_sql, dialect="duckdb")
        llm_results, tokens = self.child_operator.execute(connection, query_request.model_copy(update={'query': purged_sql}))
        result_table = str(uuid.uuid4()).replace('-', '_')
        connection.execute(f"CREATE TABLE {result_table} AS {purged_sql} LIMIT 0")

        parsed = sqlglot.parse_one(purged_sql)
        columns = [e.alias_or_name for e in parsed.expressions] if isinstance(parsed, exp.Select) else []
        placeholders = ', '.join(['?' for _ in columns])
        column_names = ', '.join(columns)
        insert_query = f"INSERT INTO {result_table} ({column_names}) VALUES ({placeholders})"

        for result in llm_results:
            connection.execute(insert_query, [getattr(result, col, None) for col in columns])

        result = connection.execute(f"SELECT * FROM {result_table} {where_condition}").fetchall()
        columns = [desc[0] for desc in connection.description]
        result_dicts = [dict(zip(columns, row)) for row in result]
        connection.close()
        result_model = self.create_shallow_result_model(
            self.extract_schema_from_sql(original_sql, query_request.creational_queries)
        )
        return result_model(results=result_dicts).results, tokens

