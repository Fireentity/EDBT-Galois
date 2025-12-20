from json.decoder import scanstring
from typing import Union, Optional, Tuple, List, Dict

from galois.llm import StructuredOutputLLM, StructuredOutputIBMLLM
from galois.operators import JoinBreakerOperator, TableScanOperator, StructuredOutputOperator, \
    ConditionalPushdownOperator, KeyScanOperator
from galois.operators.physical.conditional_scanner_operator import ConditionalScannerOperator
from galois.requests import QueryRequest


class GaloisFQueryExecutor:
    def __init__(self,
                 llm: Union[StructuredOutputIBMLLM, StructuredOutputLLM],
                 threshold: float,
                 logical_op_threshold: float,
                 max_scan_iterations: int,
                 low_confidence_initial_user_prompt: str,
                 low_confidence_initial_system_prompt: str,
                 low_confidence_continuation_user_prompt: str,
                 low_confidence_continuation_system_prompt: str,
                 high_confidence_initial_user_prompt: str,
                 high_confidence_initial_system_prompt: str,
                 high_confidence_continuation_user_prompt: str,
                 high_confidence_continuation_system_prompt: str,
                 tuple_system_prompt: str,
                 tuple_user_prompt: str,
                 scan_confidence_system_prompt: str,
                 scan_confidence_user_prompt: str,
                 filter_confidence_system_prompt: str,
                 filter_confidence_user_prompt: str,
                 ):
        self.root_operator = JoinBreakerOperator(
            child_operator=ConditionalPushdownOperator(
                estimator_llm=llm,
                threshold=logical_op_threshold,
                filter_confidence_system_prompt=filter_confidence_system_prompt,
                filter_confidence_user_prompt=filter_confidence_user_prompt,
                child_operator=ConditionalScannerOperator(
                    scan_confidence_system_prompt=scan_confidence_system_prompt,
                    scan_confidence_user_prompt=scan_confidence_user_prompt,
                    threshold=threshold,
                    routing_llm=llm,
                    high_confidence_operator=KeyScanOperator(
                        max_key_iterations=max_scan_iterations,
                        initial_system_prompt=high_confidence_initial_system_prompt,
                        initial_user_prompt=high_confidence_initial_user_prompt,
                        continuation_system_prompt=high_confidence_continuation_system_prompt,
                        continuation_user_prompt=high_confidence_continuation_user_prompt,
                        tuple_system_prompt=tuple_system_prompt,
                        tuple_user_prompt=tuple_user_prompt,
                        key_operator=StructuredOutputOperator(
                            llm=llm
                        ),
                        tuple_operator=StructuredOutputOperator(
                            llm=llm
                        )
                    ),
                    low_confidence_operator=TableScanOperator(
                        max_iterations=max_scan_iterations,
                        initial_system_prompt=low_confidence_initial_system_prompt,
                        initial_user_prompt=low_confidence_initial_user_prompt,
                        continuation_system_prompt=low_confidence_continuation_system_prompt,
                        continuation_user_prompt=low_confidence_continuation_user_prompt,
                        tuple_operator=StructuredOutputOperator(
                            llm=llm
                        )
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
