# galois/operators/physical/table_scan_operator.py

import logging
from typing import Tuple, List, Optional, Union, Set, Any
from pydantic import BaseModel, Field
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


class TableScanOperator(Operator, SQLToJSONSchemaMixin):
    """
    TableScan operator that implements iterative full-tuple retrieval.

    Unlike KeyScanOperator which first retrieves keys then tuples, this operator
    directly prompts the LLM to extract complete tuples matching the query.

    The operator iteratively requests additional data until either:
    - The LLM returns an empty response
    - No new tuples are found in an iteration
    - Max iterations is reached
    """

    def __init__(self,
                 tuple_operator: Union[DiceOperator, JsonModeOperator, StructuredOutputOperator],
                 initial_system_prompt: str,
                 initial_user_prompt: str,
                 max_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str):
        """
        Args:
            tuple_operator: Operator for extracting full tuples
            initial_system_prompt: System prompt for initial tuple extraction
            initial_user_prompt: User prompt for initial tuple extraction
            max_iterations: Maximum number of iterations for tuple retrieval
            continuation_user_prompt: User prompt template for subsequent tuple requests.
                                     Should contain {SEEN_TUPLES} placeholder for already-retrieved tuples.
            continuation_system_prompt: System prompt template for subsequent tuple requests
        """
        self.tuple_operator = tuple_operator
        self.initial_system_prompt = initial_system_prompt
        self.initial_user_prompt = initial_user_prompt
        self.max_iterations = max_iterations
        self.continuation_user_prompt = continuation_user_prompt
        self.continuation_system_prompt = continuation_system_prompt

    def extract_tuple_signature(self, tuple_result: BaseModel) -> tuple:
        """
        Extract a hashable tuple representing the entire record.

        This creates a signature from all fields in the tuple to enable
        duplicate detection across iterations.

        Args:
            tuple_result: A Pydantic model instance representing one tuple

        Returns:
            A hashable tuple of all field values
        """
        if hasattr(tuple_result, 'model_dump'):
            # Pydantic v2
            data = tuple_result.model_dump()
        elif hasattr(tuple_result, 'dict'):
            # Pydantic v1
            data = tuple_result.dict()
        else:
            # Fallback for dict-like objects
            data = dict(tuple_result)

        # Sort keys for consistent ordering
        sorted_items = sorted(data.items())
        # Convert values to strings for hashability
        return tuple((k, str(v)) for k, v in sorted_items)

    def format_seen_tuples(self, seen_tuples: Set[tuple], limit: int = 50) -> str:
        """
        Format already-seen tuples as a human-readable string for the continuation prompt.

        Args:
            seen_tuples: Set of tuple signatures
            limit: Maximum number of tuples to display (to avoid context overflow)

        Returns:
            Formatted string representation of seen tuples
        """
        if not seen_tuples:
            return "None"

        formatted_tuples = []
        for i, tuple_sig in enumerate(seen_tuples):
            if i >= limit:
                remaining = len(seen_tuples) - limit
                formatted_tuples.append(f"... and {remaining} more tuples")
                break

            # Convert tuple signature back to dict representation
            tuple_dict = dict(tuple_sig)
            formatted_tuples.append(str(tuple_dict))

        return "\n".join(formatted_tuples)

    def execute(
            self,
            connection,
            query_request: QueryRequest,
            user_prompt: Optional[str] = None,
            system_prompt: Optional[str] = None
    ) -> Tuple[List[BaseModel], int]:
        """
        Execute the table scan with iterative tuple retrieval.

        Args:
            connection: DuckDB connection
            query_request: The query request containing SQL and schema
            user_prompt: Optional override for user prompt
            system_prompt: Optional override for system prompt

        Returns:
            Tuple of (list of result tuples, total token count)
        """
        all_tuples = []
        seen_tuple_signatures: Set[tuple] = set()
        total_tokens = 0

        logger.info(f"Starting multi-round table scan (max {self.max_iterations} iterations)")

        for iteration in range(self.max_iterations):
            # Determine which prompts to use
            if iteration == 0:
                replacements = {
                    'QUERY': query_request.query,
                    'DB_DESCRIPTION': query_request.db_description.model_dump_json()
                }
                # First iteration: use default prompts
                current_user_prompt = Template(self.initial_user_prompt).safe_substitute(replacements)
                current_system_prompt = Template(self.initial_system_prompt).safe_substitute(replacements)
                logger.info(f"Iteration {iteration + 1}: Initial tuple extraction")
            else:
                # Subsequent iterations: use continuation prompts with seen tuples
                seen_tuples_formatted = self.format_seen_tuples(seen_tuple_signatures)
                replacements = {
                    'SEEN_TUPLES': seen_tuples_formatted,
                    'QUERY': query_request.query,
                    'DB_DESCRIPTION': query_request.db_description.model_dump_json()
                }

                current_user_prompt = Template(self.continuation_user_prompt).safe_substitute(replacements)
                current_system_prompt = Template(self.continuation_system_prompt).safe_substitute(replacements)
                logger.info(
                    f"Iteration {iteration + 1}: Requesting additional tuples "
                    f"({len(seen_tuple_signatures)} tuples already found)"
                )

            # Execute tuple extraction
            tuple_results, tuple_tokens = self.tuple_operator.execute(
                connection,
                query_request,
                user_prompt=current_user_prompt if iteration > 0 else user_prompt,
                system_prompt=current_system_prompt if iteration > 0 else system_prompt
            )
            total_tokens += tuple_tokens

            # Check if we got any results
            if not tuple_results:
                logger.info(f"Iteration {iteration + 1}: Empty response, stopping")
                break

            # Track new tuples
            new_tuples_count = 0
            for tuple_result in tuple_results:
                tuple_sig = self.extract_tuple_signature(tuple_result)

                if tuple_sig not in seen_tuple_signatures:
                    seen_tuple_signatures.add(tuple_sig)
                    all_tuples.append(tuple_result)
                    new_tuples_count += 1

            logger.info(
                f"Iteration {iteration + 1}: Found {new_tuples_count} new tuples "
                f"({len(all_tuples)} total)"
            )

            # Stop if no new tuples were found
            if new_tuples_count == 0:
                logger.info(f"Iteration {iteration + 1}: No new tuples found, stopping")
                break

        logger.info(
            f"Table scan complete: {len(all_tuples)} unique tuples found "
            f"after {iteration + 1} iterations"
        )
        return all_tuples, total_tokens
