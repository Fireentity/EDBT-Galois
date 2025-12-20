from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_f_query_executor import GaloisFQueryExecutor


class GaloisFQueryExecutorConfig(BaseModel):
    kind: Literal["galois-f"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    threshold: float
    logical_op_threshold: float = 0.6
    max_scan_iterations: int
    low_confidence_initial_user_prompt: str
    low_confidence_initial_system_prompt: str
    low_confidence_continuation_user_prompt: str
    low_confidence_continuation_system_prompt: str
    high_confidence_initial_user_prompt: str
    high_confidence_initial_system_prompt: str
    high_confidence_continuation_user_prompt: str
    high_confidence_continuation_system_prompt: str
    tuple_system_prompt: str
    tuple_user_prompt: str
    scan_confidence_system_prompt: str
    scan_confidence_user_prompt: str
    filter_confidence_system_prompt: str
    filter_confidence_user_prompt: str

    def to_runtime(self) -> GaloisFQueryExecutor:
        return GaloisFQueryExecutor(
            llm=self.llm.to_runtime(),
            threshold=self.threshold,
            logical_op_threshold=self.logical_op_threshold,
            max_scan_iterations=self.max_scan_iterations,
            low_confidence_initial_user_prompt=self.low_confidence_initial_user_prompt,
            low_confidence_initial_system_prompt=self.low_confidence_initial_system_prompt,
            low_confidence_continuation_user_prompt=self.low_confidence_continuation_user_prompt,
            low_confidence_continuation_system_prompt=self.low_confidence_continuation_system_prompt,
            high_confidence_initial_user_prompt = self.high_confidence_initial_user_prompt,
            high_confidence_initial_system_prompt = self.high_confidence_initial_system_prompt,
            high_confidence_continuation_user_prompt = self.high_confidence_continuation_user_prompt,
            high_confidence_continuation_system_prompt = self.high_confidence_continuation_system_prompt,
            tuple_system_prompt =self.tuple_system_prompt,
            tuple_user_prompt=self.tuple_user_prompt,
            scan_confidence_system_prompt=self.scan_confidence_system_prompt,
            scan_confidence_user_prompt=self.scan_confidence_user_prompt,
            filter_confidence_system_prompt=self.filter_confidence_system_prompt,
            filter_confidence_user_prompt=self.filter_confidence_user_prompt
        )
