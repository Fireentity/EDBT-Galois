from typing import Literal, Union

from pydantic import BaseModel, Field
from sqlglot import condition

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_s_query_executor import GaloisSQueryExecutor


class GaloisSQueryExecutorConfig(BaseModel):
    kind: Literal["galois-s"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    threshold: float
    initial_user_prompt: str
    initial_system_prompt: str
    max_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str
    logical_confidence_user_prompt: str
    condition_confidence_system_prompt: str

    def to_runtime(self) -> GaloisSQueryExecutor:
        return GaloisSQueryExecutor(
            llm=self.llm.to_runtime(),
            threshold=self.threshold,
            initial_user_prompt=self.initial_user_prompt,
            initial_system_prompt=self.initial_system_prompt,
            max_iterations=self.max_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt,
            filter_confidence_user_prompt=self.logical_confidence_user_prompt,
            condition_confidence_system_prompt=self.condition_confidence_system_prompt
        )
