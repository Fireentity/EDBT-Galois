from typing import Union, Optional, Dict, List, Tuple

from galois.llm import StructuredOutputLLM, StructuredOutputIBMLLM
from galois.operators import JoinBreakerOperator, TableScanOperator, StructuredOutputOperator
from galois.requests import QueryRequest


class GaloisAQueryExecutor:
    def __init__(self,
                 llm: Union[StructuredOutputIBMLLM, StructuredOutputLLM],
                 initial_user_prompt: str,
                 initial_system_prompt: str,
                 max_scan_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str):
        self.root_operator = JoinBreakerOperator(
            TableScanOperator(
                tuple_operator=StructuredOutputOperator(llm),
                initial_system_prompt=initial_system_prompt,
                initial_user_prompt=initial_user_prompt,
                max_iterations=max_scan_iterations,
                continuation_user_prompt=continuation_user_prompt,
                continuation_system_prompt=continuation_system_prompt
            )
        )

    def execute(
        self,
        connection,
        query_request: QueryRequest,
        user_prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Tuple[List[Dict], int]:
        return self.root_operator.execute(connection, query_request, user_prompt, system_prompt)
