import json
import logging
from typing import List, Tuple, Any
from sqlglot.optimizer.qualify import qualify

import duckdb
import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from .mixin.fuzzy_matcher_mixin import FuzzyMatcherMixin
from .sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from ..llm.structured_output_llm import StructuredOutputLLM
from ..query_executors.query_executor import QueryExecutor
from ..requests.query_request import QueryRequest

logger = logging.getLogger(__name__)


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class NoPushdownStructuredOutputQueryExecutor(QueryExecutor, SQLToJSONSchemaMixin, FuzzyMatcherMixin):
    """
    Query executor that separates knowledge retrieval from filtering:
    1. Extracts base query (SELECT columns FROM table) without WHERE/LIMIT/ORDER BY
    2. Sends base query to LLM to retrieve all relevant facts
    3. Stores LLM results in DuckDB in-memory database
    4. Applies WHERE clauses, ORDER BY, LIMIT as standard SQL operations on DuckDB
    """

    def __init__(self, user_prompt: str, system_prompt: str, llm: StructuredOutputLLM,
                 fuzzy_threshold: float = 80.0):
        self.llm = llm
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt
        self.fuzzy_threshold = fuzzy_threshold

    def _extract_tables_and_columns(self, sql_statement):
        """Extract tables and their used columns from a SQL query."""
        parsed = sqlglot.parse_one(sql_statement)
        qualified = qualify(parsed, infer_schema=True, validate_qualify_columns=False)
        table_columns = {}

        for column in qualified.find_all(exp.Column):
            table_ref = column.table
            column_name = column.name

            if not table_ref:
                continue

            if table_ref not in table_columns:
                table_columns[table_ref] = []

            if column_name not in table_columns[table_ref]:
                table_columns[table_ref].append(column_name)

        return table_columns

    def _extract_table_aliases(self, sql_statement):
        """Extract table names and their aliases."""
        parsed = sqlglot.parse_one(sql_statement)
        alias_to_table = {}

        for table in parsed.find_all(exp.Table):
            table_name = table.name
            alias = table.alias_or_name
            alias_to_table[alias] = table_name

        return alias_to_table

    def _generate_query_with_pk_and_fields(self, table_name, primary_keys, fields):
        """Generate SELECT query with primary key and specific fields."""
        all_fields = primary_keys

        for field in fields:
            if field not in all_fields:
                all_fields.append(field)

        fields_str = ", ".join(all_fields)
        return f"SELECT {fields_str} FROM {table_name}"

    def _process_sql_with_joins(self, sql_statement, primary_keys):
        """
        Extract tables from SQL with JOINs and generate queries with PKs and used fields.
        Never nesting approach: early validation, flat structure.
        """
        alias_to_table = self._extract_table_aliases(sql_statement)
        table_columns = self._extract_tables_and_columns(sql_statement)
        queries = {}

        for idx, (alias, columns) in enumerate(table_columns.items(), 1):
            table_name = alias_to_table.get(alias, alias)

            pk = primary_keys.get(table_name)

            if not pk:
                print(f"WARNING: No primary key defined for table '{table_name}'")
                continue

            query = self._generate_query_with_pk_and_fields(table_name, pk, columns)
            queries[table_name] = query

        return queries

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:

        original_sql = query_request.query
        conn = duckdb.connect(database=':memory:')

        self._register_fuzzy_functions(conn)
        self.create_tables(conn, query_request.creational_queries)
        queries = self._process_sql_with_joins(original_sql, query_request.db_description.get_table_keys())
        total_tokens = 0

        for table_name, base_query in queries.items():

            replacements = {
                'QUERY': base_query,
                'DB_DESCRIPTION': query_request.db_description.model_dump_json()
            }

            schema_dict = self.extract_schema_from_sql(base_query, query_request.creational_queries)
            result_model = self.create_result_model(schema_dict)
            llm_results, tokens = self.llm.send_query(
                self.user_prompt.format(**replacements),
                self.system_prompt.format(**replacements),
                result_model,
                self.create_shallow_result_model(schema_dict),
            )

            total_tokens += tokens
            results_list = llm_results.results if hasattr(llm_results, 'results') else llm_results

            if not results_list:
                continue

            columns = list(schema_dict.keys())
            placeholders = ', '.join(['?' for _ in columns])
            column_names = ', '.join(columns)
            insert_query = f"INSERT INTO {table_name} ({column_names}) VALUES ({placeholders})"

            for result in results_list:
                conn.execute(insert_query, [getattr(result, col, None) for col in columns])

        final_sql = self.transform_query_to_fuzzy(original_sql)
        logger.info(f"Executing modified query: {final_sql}\n")

        result = conn.execute(final_sql).fetchall()
        columns = [desc[0] for desc in conn.description]
        result_dicts = [dict(zip(columns, row)) for row in result]
        conn.close()
        result_model = self.create_shallow_result_model(
            self.extract_schema_from_sql(original_sql, query_request.creational_queries)
        )
        return result_model(results=result_dicts).results, total_tokens
