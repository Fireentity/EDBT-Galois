from typing import Union, Optional, Dict, List, Tuple

from galois.llm import StructuredOutputLLM, StructuredOutputIBMLLM
from galois.operators import JoinBreakerOperator, KeyScanOperator, StructuredOutputOperator, NoPushdownOperator
from galois.requests import QueryRequest


class GaloisWOQueryExecutor:
    def __init__(self,
                 llm: Union[StructuredOutputIBMLLM, StructuredOutputLLM],
                 initial_user_prompt: str,
                 initial_system_prompt: str,
                 max_key_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str,
                 tuple_system_prompt: str,
                 tuple_user_prompt: str
                 ):
        self.root_operator = (
            NoPushdownOperator(
                JoinBreakerOperator(
                    KeyScanOperator(
                        tuple_operator=StructuredOutputOperator(llm),
                        key_operator = StructuredOutputOperator(llm),
                        initial_system_prompt=initial_system_prompt,
                        initial_user_prompt=initial_user_prompt,
                        max_key_iterations=max_key_iterations,
                        continuation_user_prompt=continuation_user_prompt,
                        continuation_system_prompt=continuation_system_prompt,
                        tuple_system_prompt = tuple_system_prompt,
                        tuple_user_prompt = tuple_user_prompt
                    )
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

