from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_wo_query_executor import GaloisWOQueryExecutor


class GaloisWOQueryExecutorConfig(BaseModel):
    kind: Literal["galois-wo"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    initial_user_prompt: str
    initial_system_prompt: str
    max_key_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str
    tuple_user_prompt: str
    tuple_system_prompt: str

    def to_runtime(self) -> GaloisWOQueryExecutor:
        return GaloisWOQueryExecutor(
            llm=self.llm.to_runtime(),
            initial_user_prompt=self.initial_user_prompt,
            initial_system_prompt=self.initial_system_prompt,
            max_key_iterations=self.max_key_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt,
            tuple_user_prompt=self.tuple_user_prompt,
            tuple_system_prompt=self.tuple_system_prompt
        )
