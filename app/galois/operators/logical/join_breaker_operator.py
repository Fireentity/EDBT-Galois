import uuid
from typing import Tuple, List, Optional, Dict, Any

import duckdb
import sqlglot
import logging
from pydantic import BaseModel
from sqlglot import exp, parse_one
from sqlglot.optimizer.qualify import qualify

from galois.operators.mixin.sql_manipulator_mixin import SQLManipulatorMixin
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest

logger = logging.getLogger(__name__)


class JoinBreakerOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):
    """
    Breaks a JOIN query into per-table LLM queries, stores results in DuckDB
    temp tables, and then runs the original JOIN purely in DuckDB.

    - No try/except
    - Flat, early-return style (no deep nesting)
    - Any OR in WHERE is never pushed to the LLM
    - Per-table queries include all referenced columns via extract_tables_and_columns
    """

    def __init__(self, child_operator: Operator):
        self.child_operator = child_operator

    def extract_join_info(self, sql: str) -> Dict[str, Any]:
        """
        Parse SQL and extract:
        - tables: [{'name': <base_name>, 'alias': <alias>}, ...]
        - where_sql: WHERE clause without the 'WHERE' keyword
        - parsed: original parsed expression
        """
        parsed = parse_one(sql, dialect="duckdb")
        qualified = qualify(parsed, infer_schema=True, validate_qualify_columns=False, quote_identifiers=False)

        tables: List[Dict[str, str]] = []
        for table in qualified.find_all(exp.Table):
            table_name = table.name
            alias = table.alias_or_name
            tables.append({"name": table_name, "alias": alias})

        where_sql = ""
        where_node = qualified.find(exp.Where)
        if where_node:
            where_sql = where_node.this.sql(dialect="duckdb")

        return {
            "tables": tables,
            "where_sql": where_sql,
            "parsed": parsed,
        }

    def has_or_condition(self, where_sql: str) -> bool:
        """
        Detect any OR in a WHERE clause using sqlglot AST, not string contains.
        """
        if not where_sql:
            return False

        wrapper = parse_one(
            f"SELECT * FROM t WHERE {where_sql}",
            dialect="duckdb",
        )
        return wrapper.find(exp.Or) is not None

    def split_where_conditions(self, where_sql: str) -> Dict[str, Any]:
        """
        Split WHERE into:
        - pushable: {table_alias: [cond_sql, ...]}
        - non_pushable: [] (we keep OR-blocked conditions out of pushdown)

        Rules:
        - If any OR is present anywhere, do not push any condition.
        - Otherwise, push only simple comparisons that reference exactly one table alias.
        """
        if not where_sql:
            return {"pushable": {}, "non_pushable": []}

        if self.has_or_condition(where_sql):
            # Requirement: any OR causes us not to push WHERE to the LLM.
            return {"pushable": {}, "non_pushable": [where_sql]}

        wrapper = parse_one(
            f"SELECT * FROM t WHERE {where_sql}",
            dialect="duckdb",
        )
        where_node = wrapper.find(exp.Where)
        if not where_node:
            return {"pushable": {}, "non_pushable": []}

        pushable: Dict[str, List[str]] = {}
        comparison_types = (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ)

        for comp in where_node.find_all(comparison_types):
            tables_in_comp = set()
            for col in comp.find_all(exp.Column):
                if col.table:
                    tables_in_comp.add(col.table)

            # Only push comparisons that involve exactly one table alias
            if len(tables_in_comp) != 1:
                continue

            alias = next(iter(tables_in_comp))
            cond_sql = comp.sql(dialect="duckdb")

            if alias not in pushable:
                pushable[alias] = []

            if cond_sql not in pushable[alias]:
                pushable[alias].append(cond_sql)

        return {"pushable": pushable, "non_pushable": []}

    def build_table_query(
        self,
        table_info: Dict[str, str],
        columns_for_table: List[str],
        conditions: List[str],
    ) -> str:
        """
        Build a per-table query:

        SELECT <all referenced columns for this table>
        FROM <base table name>
        [WHERE <AND of pushable conditions>]
        """
        table_name = table_info["name"]
        alias = table_info["alias"]  # kept for symmetry, not used directly

        cols = sorted(set(columns_for_table))
        select_part = ", ".join(cols) if cols else "*"

        parts = [f"SELECT {select_part}", f"FROM {table_name}"]

        if conditions:
            where_clause = " AND ".join(conditions)
            parts.append(f"WHERE {where_clause}")

        return " ".join(parts)

    def rebuild_join_query(
        self,
        original_sql: str,
        temp_tables: Dict[str, str],
    ) -> str:
        """
        Replace base tables in the original SQL with temp tables, preserving
        all JOIN/WHERE/GROUP BY/ORDER BY clauses exactly as they are.
        """
        parsed = parse_one(original_sql, dialect="duckdb")

        for alias, temp_name in temp_tables.items():
            for table_node in parsed.find_all(exp.Table):
                node_alias = table_node.alias_or_name
                if node_alias == alias:
                    table_node.set("this", exp.Identifier(this=temp_name))

        return parsed.sql(dialect="duckdb")

    def execute(
        self,
        connection,
        query_request: QueryRequest,
        user_prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Tuple[List[BaseModel], int]:
        """
        1. Parse original SQL for tables and WHERE.
        2. Split WHERE into pushable per-table predicates (if no OR).
        3. Use extract_tables_and_columns to get referenced columns per table.
        4. For each table:
           - Build a stand-alone query with pushable filters only.
           - Call child_operator on that query (LLM).
           - Materialize results into a DuckDB temp table.
        5. Rewrite original SQL to reference temp tables instead of base tables.
        6. Execute rewritten SQL in DuckDB and return shallow Pydantic results.
        """
        original_sql = query_request.query

        join_info = self.extract_join_info(original_sql)
        tables = join_info["tables"]
        where_sql = join_info["where_sql"]

        split_result = self.split_where_conditions(where_sql) if where_sql else {
            "pushable": {},
            "non_pushable": [],
        }
        pushable: Dict[str, List[str]] = split_result["pushable"]

        # All referenced columns per table alias (SELECT, JOIN, WHERE, etc.)
        table_columns = self.extract_tables_and_columns(original_sql)

        total_tokens = 0
        temp_tables: Dict[str, str] = {}

        for table_info in tables:
            alias = table_info["alias"]

            columns_for_table = table_columns.get(alias, [])
            table_conditions = pushable.get(alias, [])

            table_query = self.build_table_query(
                table_info,
                columns_for_table,
                table_conditions,
            )

            table_request = query_request.model_copy(update={"query": table_query})

            logger.info("\njoin-broken query: %s\n", table_query)

            llm_results, tokens = self.child_operator.execute(
                connection,
                table_request,
                user_prompt,
                system_prompt,
            )
            total_tokens += tokens

            parsed = sqlglot.parse_one(table_query)
            temp_table_name = parsed.find(exp.Table)
            temp_tables[alias] = temp_table_name.name

            schema_dict = self.extract_schema_from_sql(
                connection,
                table_query,
                query_request.creational_queries,
            )
            columns = list(schema_dict.keys())

            logger.info(f"\nnow executing: CREATE OR REPLACE TABLE {temp_table_name} AS {table_query} LIMIT 0")

            connection.execute(
                f"CREATE OR REPLACE TABLE {temp_table_name} AS {table_query} LIMIT 0"
            )


            results_list = llm_results if isinstance(llm_results, list) else [llm_results]
            if not columns:
                continue

            logger.info(f"Inserting {len(results_list)} rows into {temp_table_name}")

            placeholders = ", ".join("?" for _ in columns)
            column_names = ", ".join(columns)
            insert_sql = (
                f"INSERT INTO {temp_table_name} ({column_names}) "
                f"VALUES ({placeholders})"
            )

            for result in results_list:
                values = [getattr(result, col, None) for col in columns]
                connection.execute(insert_sql, values)

            # Verify data was inserted
            verify_sql = f"SELECT COUNT(*) as cnt FROM {temp_table_name}"
            count_result = connection.execute(verify_sql).fetchone()
            logger.info(f"Verification: {temp_table_name} now has {count_result[0]} rows")


        final_sql = self.rebuild_join_query(original_sql, temp_tables)

        final_sql = self.transform_query_to_fuzzy(connection, final_sql)


        logger.info("\n joining the individual tables with sql: %s\n", final_sql)

        rows = connection.execute(final_sql).fetchall()
        out_columns = [desc[0] for desc in connection.description]
        result_dicts = [dict(zip(out_columns, row)) for row in rows]

        logger.info(f"Final result after join: {len(rows)} rows")

        result_model = self.create_shallow_result_model(
            self.extract_schema_from_sql(connection, original_sql, query_request.creational_queries)
        )

        return result_model(results=result_dicts).results, total_tokens
