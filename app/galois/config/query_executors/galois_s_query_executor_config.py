from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_s_query_executor import GaloisSQueryExecutor


class GaloisSQueryExecutorConfig(BaseModel):
    kind: Literal["galois-s"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    estimator_llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig]
    threshold: float
    initial_user_prompt: str
    initial_system_prompt: str
    max_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str
    logical_confidence_user_prompt: str
    logical_confidence_system_prompt: str

    def to_runtime(self) -> GaloisAQueryExecutor:
        return GaloisAQueryExecutor(
            self.llm.to_runtime(),
            self.estimator_llm.to_runtime(),
            self.threshold,
            self.initial_user_prompt,
            self.initial_system_prompt,
            self.max_iterations,
            self.continuation_user_prompt,
            self.continuation_system_prompt,
            self.logical_confidence_user_prompt,
            self.logical_confidence_system_prompt
        )
