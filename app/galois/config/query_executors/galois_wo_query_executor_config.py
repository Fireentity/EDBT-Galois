from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_a_query_executor import GaloisAQueryExecutor


class GaloisWOQueryExecutorConfig(BaseModel):
    kind: Literal["galois-wo"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    initial_user_prompt: str
    initial_system_prompt: str
    max_key_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str

    def to_runtime(self) -> GaloisWOQueryExecutor:
        return GaloisWOQueryExecutor(
            self.llm.to_runtime(),
            self.initial_user_prompt,
            self.initial_system_prompt,
            self.max_key_iterations,
            self.continuation_user_prompt,
            self.continuation_system_prompt
        )
