from typing import Union

from galois.llm import StructuredOutputLLM, StructuredOutputIBMLLM
from galois.operators import JoinBreakerOperator, TableScanOperator, StructuredOutputOperator, NoPushdownOperator


class GaloisWOQueryExecutor:
    def __init__(self,
                 llm: Union[StructuredOutputIBMLLM, StructuredOutputLLM],
                 initial_user_prompt: str,
                 initial_system_prompt: str,
                 max_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str):
        self.root_operator = (
            NoPushdownOperator(
                JoinBreakerOperator(
                    KeyScanOperator(
                        tuple_operator=StructuredOutputOperator(llm),
                        key_operator = StructuredOutputOperator(llm),
                        initial_system_prompt=initial_system_prompt,
                        initial_user_prompt=initial_user_prompt,
                        max_iterations=max_iterations,
                        continuation_user_prompt=continuation_user_prompt,
                        continuation_system_prompt=continuation_system_prompt
                    )
                )
            )
        )

    def execute(self, query):
        pass
