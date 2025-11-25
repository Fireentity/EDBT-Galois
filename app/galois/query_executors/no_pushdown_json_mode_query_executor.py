from typing import List, Tuple, Any, Optional, Dict
from sqlglot import parse_one, exp
from pydantic import BaseModel, Field

from ..parser.sql_parser import extract_base_query
from ..llm.json_mode_llm import JsonModeLLM
from ..query_executors.query_executor import QueryExecutor
from ..requests.query_request import QueryRequest
import duckdb
import logging

logger = logging.getLogger(__name__)


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results",default=[])


class NoPushdownJsonModeQueryExecutor(QueryExecutor):
    """
    Query executor that separates knowledge retrieval from filtering:
    1. Extracts base query (SELECT columns FROM table) without WHERE/LIMIT/ORDER BY
    2. Sends base query to LLM to retrieve all relevant facts
    3. Stores LLM results in DuckDB in-memory database
    4. Applies WHERE clauses, ORDER BY, LIMIT as standard SQL operations on DuckDB
    """
    def __init__(self, user_prompt: str, system_prompt: str, llm: JsonModeLLM):
        self.llm = llm
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt



    def _infer_schema_from_results(self, results: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Infer column types from the first result row.

        Args:
            results: List of result dictionaries

        Returns:
            Dictionary mapping column names to DuckDB types
        """
        if not results:
            return {}

        schema = {}
        first_row = results[0]

        for col_name, value in first_row.items():
            if value is None:
                schema[col_name] = "VARCHAR"
            elif isinstance(value, bool):
                schema[col_name] = "BOOLEAN"
            elif isinstance(value, int):
                schema[col_name] = "INTEGER"
            elif isinstance(value, float):
                schema[col_name] = "DOUBLE"
            else:
                schema[col_name] = "VARCHAR"

        return schema

    def _create_temp_table(self, conn: duckdb.DuckDBPyConnection, schema: Dict[str, str]) -> None:
        """
        Create temporary table in DuckDB for storing LLM results.

        Args:
            conn: DuckDB connection
            schema: Dictionary mapping column names to types
        """
        if not schema:
            return

        columns = [f"{col_name} {col_type}" for col_name, col_type in schema.items()]
        create_sql = f"CREATE TABLE llm_results ({', '.join(columns)})"
        conn.execute(create_sql)

    def _insert_results_to_duckdb(
            self,
            conn: duckdb.DuckDBPyConnection,
            results: List[Dict[str, Any]],
            schema: Dict[str, str]
    ) -> None:
        """
        Insert LLM results into DuckDB table.

        Args:
            conn: DuckDB connection
            results: List of result dictionaries from LLM
            schema: Schema dictionary for column types
        """
        if not results or not schema:
            return

        columns = list(schema.keys())
        placeholders = ", ".join(["?" for _ in columns])
        insert_sql = f"INSERT INTO llm_results ({', '.join(columns)}) VALUES ({placeholders})"

        # Insert each row
        for row in results:
            values = [row.get(col) for col in columns]
            conn.execute(insert_sql, values)

    def _apply_filters(
            self,
            conn: duckdb.DuckDBPyConnection,
            original_sql: str
    ) -> List[Dict[str, Any]]:
        """
        Apply WHERE, ORDER BY, LIMIT clauses from original query on DuckDB.

        Args:
            conn: DuckDB connection with llm_results table populated
            original_sql: Original SQL query with all clauses

        Returns:
            Final filtered and sorted results
        """
        # Parse original query
        parsed = parse_one(original_sql)

        # Replace the FROM clause with llm_results (no alias)
        from_clause = exp.From(
            this=exp.Table(this=exp.Identifier(this="llm_results"))
        )
        parsed.set("from", from_clause)

        # Remove DISTINCT since we already applied it in base query
        parsed.set("distinct", None)

        # Remove table qualifiers from all column references
        # Transform m.column to just column
        for column in parsed.find_all(exp.Column):
            if column.table:
                # Remove the table/alias prefix
                column.set("table", None)

        final_sql = parsed.sql()
        logger.debug(f"Final SQL with filters: {final_sql}")

        # Execute on DuckDB
        result = conn.execute(final_sql).fetchall()

        # Get column names
        description = conn.description
        columns = [desc[0] for desc in description]

        # Convert to list of dictionaries
        return [dict(zip(columns, row)) for row in result]

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:

        original_sql = query_request.query
        logger.info(f"Original SQL query: {original_sql}")

        # Step 1: Extract base query (no filters)
        base_query = extract_base_query(original_sql)

        # Step 2: Send base query to LLM
        replacements = {
            'QUERY': base_query,
            'DB_DESCRIPTION': query_request.db_description
        }

        llm_results, tokens = self.llm.send_query(
            self.user_prompt.format(**replacements),
            self.system_prompt.format(**replacements),
            ResponseModel
        )

        # extract results
        results_list = llm_results

        # If no results from LLM, return empty
        if not results_list:
            return [], tokens

        # Step 3: Create in-memory DuckDB, create the results table, and insert LLM results

        # Step 4: Apply filters using original query structure

         # Step 3: Create in-memory DuckDB and load results
        conn = duckdb.connect(":memory:")


        try:
            # Infer schema from results
            schema = self._infer_schema_from_results(results_list)
            logger.info(f"Inferred schema: {schema}")

             # Create table
            self._create_temp_table(conn, schema)
            logger.debug("Created DuckDB temp table")

            # Insert LLM results
            self._insert_results_to_duckdb(conn, results_list, schema)

            # Step 4: Apply filters using original query structure
            filtered_results = self._apply_filters(conn, original_sql)
            logger.info(f"After applying filters: {len(filtered_results)} results")

            return filtered_results, tokens

        finally:
            conn.close()

