import json
import logging
from typing import Tuple, List, Any, Optional, Union, Set
from pydantic import BaseModel, Field
from sqlglot import parse_one, exp
import sqlglot
from sqlglot.optimizer.qualify import qualify
from string import Template
from galois.requests.query_request import QueryRequest

from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.operators.physical.dice_operator import DiceOperator
from galois.operators.physical.json_mode_operator import JsonModeOperator
from galois.operators.physical.structured_output_operator import StructuredOutputOperator

logger = logging.getLogger(__name__)


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class KeyScanOperator(Operator, SQLToJSONSchemaMixin):
    """
    KeyScan operator that implements two-phase data retrieval:
    1. Retrieves primary keys from LLM using modified query (with multi-round support)
    2. Retrieves complete tuples using keys from step 1

    This operator works with joins without splitting them.
    """

    def __init__(self,
                 key_operator: Union[DiceOperator, JsonModeOperator, StructuredOutputOperator],
                 tuple_operator: Union[DiceOperator, JsonModeOperator, StructuredOutputOperator],
                 tuple_system_prompt: str,
                 tuple_user_prompt: str,
                 max_key_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str):
        """
        Args:
            key_operator: Operator for extracting keys
            tuple_operator: Operator for extracting full tuples
            tuple_system_prompt: System prompt for tuple extraction
            tuple_user_prompt: User prompt for tuple extraction
            max_key_iterations: Maximum number of times to query for more keys
            continuation_user_prompt: User prompt template for subsequent key requests.
                                     Should contain {SEEN_KEYS} placeholder for already-seen keys.
            continuation_system_prompt: System prompt template for subsequent key requests
        """
        self.key_operator = key_operator
        self.tuple_operator = tuple_operator
        self.tuple_system_prompt = tuple_system_prompt
        self.tuple_user_prompt = tuple_user_prompt
        self.max_key_iterations = max_key_iterations
        self.continuation_user_prompt = continuation_user_prompt
        self.continuation_system_prompt = continuation_system_prompt

    def extract_primary_keys_from_tables(self, sql_statement: str, primary_keys: dict) -> List[str]:
        parsed = qualify(sqlglot.parse_one(sql_statement), infer_schema=True, validate_qualify_columns=False)

        table_to_alias = {}
        for table in parsed.find_all(exp.Table):
            table_name = table.name
            alias = table.alias_or_name
            table_to_alias[table_name] = alias

        pk_columns = []
        for table_name, alias in table_to_alias.items():
            keys = primary_keys.get(table_name, [])
            for key in keys:
                pk_columns.append(f"{alias}.{key}")

        return pk_columns

    def create_key_only_query(self, sql_statement: str, primary_keys: dict) -> str:
        pk_columns = self.extract_primary_keys_from_tables(sql_statement, primary_keys)

        parsed = parse_one(sql_statement)

        parsed.set("expressions", [])
        for pkcol in pk_columns:
            # Split "alias.column" into parts
            table, col = pkcol.split(".", 1)
            parsed.select(
                exp.column(col, table=table),
                append=True,
                copy=False,
            )
        parsed.set("distinct", exp.Distinct())

        return parsed.sql()

    def extract_original_select_columns(self, sql_statement: str) -> List[str]:
        parsed = parse_one(sql_statement)
        columns = []

        for expr in parsed.expressions:
            column_name = expr.alias_or_name
            columns.append(column_name)

        return columns

    def create_tuple_query_with_keys(self, sql_statement: str, key_values: dict) -> str:
        parsed = parse_one(sql_statement)

        conditions = []
        for key_col, key_val in key_values.items():
            col_exp = exp.column(key_col)
            val_exp = exp.Literal.string(str(key_val))
            condition = exp.EQ(this=col_exp, expression=val_exp)
            conditions.append(condition)

        combined_condition = conditions[0]
        for cond in conditions[1:]:
            combined_condition = exp.And(this=combined_condition, expression=cond)

        parsed.set("where", exp.Where(this=combined_condition))

        parsed.args.pop("order", None)
        parsed.args.pop("limit", None)
        parsed.args.pop("offset", None)

        return parsed.sql()

    def extract_key_columns_from_query(self, sql_statement: str, primary_keys: dict) -> List[str]:
        pk_columns = self.extract_primary_keys_from_tables(sql_statement, primary_keys)
        key_names = [col.split(".")[-1] if "." in col else col for col in pk_columns]
        return key_names

    def build_key_value_dict(self, key_result: dict, key_columns: List[str]) -> dict:
        key_dict = {}
        for key_col in key_columns:
            value = key_result.get(key_col)
            key_dict[key_col] = value

        return key_dict

    def extract_key_tuple(self, key_result: BaseModel, key_columns: List[str]) -> tuple:
        """Extract a hashable tuple of key values from a key result."""
        return tuple(getattr(key_result, key_col, None) for key_col in key_columns)

    def format_seen_keys(self, seen_keys: Set[tuple], key_columns: List[str]) -> str:
        """Format seen keys as a human-readable string for the continuation prompt."""
        if not seen_keys:
            return "None"

        formatted_keys = []
        for key_tuple in seen_keys:
            key_dict = dict(zip(key_columns, key_tuple))
            formatted_keys.append(str(key_dict))

        return "\n".join(formatted_keys)

    def execute(
            self,
            connection,
            query_request: QueryRequest,
            user_prompt: Optional[str] = None,
            system_prompt: Optional[str] = None
    ) -> Tuple[List[BaseModel], int]:
        original_sql = query_request.query
        primary_keys = query_request.get_table_keys()

        key_query = self.create_key_only_query(original_sql, primary_keys)
        key_request = query_request.model_copy(update={"query": key_query})
        key_columns = self.extract_key_columns_from_query(original_sql, primary_keys)

        # Multi-round key extraction
        all_key_results = []
        seen_keys: Set[tuple] = set()
        total_tokens = 0

        logger.info(f"Starting multi-round key extraction (max {self.max_key_iterations} iterations)")

        for iteration in range(self.max_key_iterations):
            # Determine which prompts to use
            if iteration == 0:
                current_user_prompt = None
                current_system_prompt = None
                logger.info(f"Iteration {iteration + 1}: Initial key extraction")
            else:
                seen_keys_formatted = self.format_seen_keys(seen_keys, key_columns)
                replacements = {
                    'SEEN_KEYS': seen_keys_formatted,
                    'QUERY': query_request.query,
                    'DB_DESCRIPTION': query_request.db_description.model_dump_json()
                }

                current_user_prompt = Template(self.continuation_user_prompt).safe_substitute(replacements)
                current_system_prompt = Template(self.continuation_system_prompt).safe_substitute(replacements)
                logger.info(
                    f"Iteration {iteration + 1}: Requesting keys not in seen set ({len(seen_keys)} keys already found)")

            # Execute key extraction
            key_results, key_tokens = self.key_operator.execute(
                connection,
                key_request,
                user_prompt=current_user_prompt,
                system_prompt=current_system_prompt
            )
            total_tokens += key_tokens

            # Check if we got any new results
            if not key_results:
                logger.info(f"Iteration {iteration + 1}: Empty response, stopping")
                break

            # Track new keys
            new_keys_count = 0
            for key_result in key_results:
                key_tuple = self.extract_key_tuple(key_result, key_columns)

                if key_tuple not in seen_keys:
                    seen_keys.add(key_tuple)
                    all_key_results.append(key_result)
                    new_keys_count += 1

            logger.info(f"Iteration {iteration + 1}: Found {new_keys_count} new keys ({len(all_key_results)} total)")

            # Stop if no new keys were found
            if new_keys_count == 0:
                logger.info(f"Iteration {iteration + 1}: No new keys found, stopping")
                break

        logger.info(
            f"Key extraction complete: {len(all_key_results)} unique keys found after {iteration + 1} iterations")

        # Now retrieve complete tuples for all collected keys
        all_tuples = []

        for key_result in all_key_results:
            key_dict = {}
            for key_col in key_columns:
                value = getattr(key_result, key_col, None)
                key_dict[key_col] = value

            tuple_query = self.create_tuple_query_with_keys(
                original_sql,
                key_dict
            )

            tuple_request = query_request.model_copy(update={"query": tuple_query})
            tuple_results, tuple_tokens = self.tuple_operator.execute(
                connection,
                tuple_request,
                user_prompt=self.tuple_user_prompt,
                system_prompt=self.tuple_system_prompt
            )

            total_tokens += tuple_tokens
            all_tuples.extend(tuple_results)

        logger.info(f"Tuple extraction complete: {len(all_tuples)} tuples retrieved")
        return all_tuples, total_tokens
