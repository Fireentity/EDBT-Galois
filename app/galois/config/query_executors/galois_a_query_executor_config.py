from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_a_query_executor import GaloisAQueryExecutor


class GaloisAQueryExecutorConfig(BaseModel):
    kind: Literal["galois-a"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    initial_user_prompt: str
    initial_system_prompt: str
    max_scan_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str

    def to_runtime(self) -> GaloisAQueryExecutor:
        return GaloisAQueryExecutor(
            llm=self.llm.to_runtime(),
            initial_user_prompt=self.initial_user_prompt,
            initial_system_prompt=self.initial_system_prompt,
            max_scan_iterations=self.max_scan_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt
        )
