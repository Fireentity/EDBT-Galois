from itertools import filterfalse
from typing import Union, Optional, List, Dict, Tuple

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.llm import StructuredOutputLLM, StructuredOutputIBMLLM
from galois.operators import JoinBreakerOperator, TableScanOperator, StructuredOutputOperator, ConditionalPushdownOperator
from galois.requests import QueryRequest


class GaloisSQueryExecutor:
    def __init__(self,
                 llm: Union[StructuredOutputIBMLLM, StructuredOutputLLM],
                 threshold: float,
                 initial_user_prompt: str,
                 initial_system_prompt: str,
                 max_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str,
                 filter_confidence_user_prompt: str,
                 condition_confidence_system_prompt: str):
        self.root_operator = JoinBreakerOperator(
            ConditionalPushdownOperator(
                estimator_llm = llm,
                threshold = threshold,
                filter_confidence_user_prompt = filter_confidence_user_prompt,
                filter_confidence_system_prompt = condition_confidence_system_prompt,
                child_operator = TableScanOperator(
                    tuple_operator=StructuredOutputOperator(
                        llm
                    ),
                    initial_system_prompt=initial_system_prompt,
                    initial_user_prompt=initial_user_prompt,
                    max_iterations=max_iterations,
                    continuation_user_prompt=continuation_user_prompt,
                    continuation_system_prompt=continuation_system_prompt
                )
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
