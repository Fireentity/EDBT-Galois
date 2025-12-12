from typing import Union

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.operators import JoinBreakerOperator, TableScanOperator, StructuredOutputOperator, ConditionalPushdownOperator



class GaloisSQueryExecutor:
    def __init__(self,
                 llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig],
                 estimator_llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig],
                 threshold: float,
                 initial_user_prompt: str,
                 initial_system_prompt: str,
                 max_iterations: int,
                 continuation_user_prompt: str,
                 continuation_system_prompt: str,
                 logical_confidence_user_prompt: str,
                 logical_confidence_system_prompt: str):
        self.root_operator = JoinBreakerOperator(
            ConditionalPushdownOperator(
                estimator_llm = estimator_llm,
                threshold = threshold,
                user_prompt = logical_confidence_user_prompt,
                system_prompt = logical_confidence_system_prompt,
                child_operator = TableScanOperator(
                    tuple_operator=StructuredOutputOperator(
                        llm.to_runtime()
                    ),
                    initial_system_prompt=initial_system_prompt,
                    initial_user_prompt=initial_user_prompt,
                    max_iterations=max_iterations,
                    continuation_user_prompt=continuation_user_prompt,
                    continuation_system_prompt=continuation_system_prompt
                )
            )
        )

    def execute(self, query):
        pass
