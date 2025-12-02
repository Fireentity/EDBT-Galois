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

    def get_where_columns_qualified(self, sql: str, dialect: str = "duckdb") -> List[Tuple[str, str]]:
        """
        Extract all column names with their table qualifiers from WHERE clause.
        Uses only sqlglot library functions.

        Args:
            sql: SQL query string
            dialect: SQL dialect (default: postgres)

        Returns:
            List of tuples (table_name, column_name). table_name can be empty string if not qualified.
        """
        parsed = parse_one(sql, dialect=dialect)
        where_clause = parsed.find(exp.Where)

        # Guard: no WHERE clause
        if not where_clause:
            return []

        # Use sqlglot's find_all to extract all columns
        columns = []
        for column in where_clause.find_all(exp.Column):
            table_name = column.table if column.table else ""
            col_name = column.name
            columns.append((table_name, col_name))

        return columns

    def get_existing_select_columns(self, parsed: exp.Expression) -> Set[Tuple[str, str]]:
        """
        Extract existing columns from SELECT clause.
        Uses only sqlglot library functions.

        Args:
            parsed: Parsed SQL expression

        Returns:
            Set of tuples (table_name, column_name)
        """
        existing_columns = set()

        # Use sqlglot's find_all to get all SELECT expressions
        for select_exp in parsed.find_all(exp.Select):
            for expr in select_exp.expressions:
                # Handle direct column references
                if isinstance(expr, exp.Column):
                    table = expr.table if expr.table else ""
                    existing_columns.add((table, expr.name))
                    continue

                # Handle aliased columns
                if isinstance(expr, exp.Alias) and isinstance(expr.this, exp.Column):
                    table = expr.this.table if expr.this.table else ""
                    existing_columns.add((table, expr.this.name))

        return existing_columns

    def add_columns_to_select(self, parsed: exp.Expression, new_columns: Set[Tuple[str, str]]) -> None:
        """
        Add new columns to SELECT clause.
        Uses only sqlglot library functions. Modifies parsed in place.

        Args:
            parsed: Parsed SQL expression
            new_columns: Set of tuples (table_name, column_name) to add
        """
        # Guard: no columns to add
        if not new_columns:
            return

        # Use sqlglot's find_all to locate SELECT nodes
        for select_node in parsed.find_all(exp.Select):
            for table_name, col_name in sorted(new_columns):
                # Guard: qualified column
                if table_name:
                    select_node.expressions.append(exp.column(col_name, table=table_name))
                    continue

                # Unqualified column
                select_node.expressions.append(exp.column(col_name))

    def remove_where_clause(self, parsed: exp.Expression) -> exp.Expression:
        return parsed.transform(lambda node: None if isinstance(node, exp.Where) else node)

    def add_where_columns_to_select(self, sql: str, dialect: str = "duckdb",
                                    remove_where: bool = True) -> Tuple[str, str]:
        """
        Add WHERE clause columns to SELECT with full qualification and optionally remove WHERE.
        No nesting, no try-catch, library-only.

        Args:
            sql: SQL query string
            dialect: SQL dialect
            remove_where: Whether to remove the WHERE clause

        Returns:
            Modified SQL query with fully qualified column names
        """
        # Parse using sqlglot
        parsed = parse_one(sql, dialect=dialect)

        # Get WHERE columns using library
        where_columns = self.get_where_columns_qualified(sql, dialect)

        # Guard: no WHERE columns found
        if not where_columns:
            if remove_where:
                parsed = self.remove_where_clause(parsed)
            return parsed.sql(dialect=dialect), ""

        # Get existing SELECT columns using library
        existing_columns = self.get_existing_select_columns(parsed)

        # Calculate new columns to add (set difference operation)
        where_columns_set = set(where_columns)
        new_columns = where_columns_set - existing_columns

        # Add new columns using library
        self.add_columns_to_select(parsed, new_columns)

        # Remove WHERE if requested
        if remove_where:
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

