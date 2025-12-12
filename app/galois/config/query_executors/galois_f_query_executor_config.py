from typing import Literal, Union

from pydantic import BaseModel, Field
from sqlglot import condition

from galois.config import IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig
from galois.query_executors.galois_f_query_executor import GaloisFQueryExecutor


class GaloisFQueryExecutorConfig(BaseModel):
    kind: Literal["galois-f"]
    llm: Union[IBMStructuredOutputLLMConfig, StructuredOutputLLMConfig] = Field(discriminator="kind")
    threshold: float
    initial_user_prompt: str
    initial_system_prompt: str
    max_key_iterations: int
    continuation_user_prompt: str
    continuation_system_prompt: str
    tuple_system_prompt: str
    tuple_user_prompt: str
    scan_confidence_system_prompt: str
    scan_confidence_user_prompt: str
    filter_confidence_system_prompt: str
    filter_confidence_user_prompt: str

    def to_runtime(self) -> GaloisFQueryExecutor:
        return GaloisSQueryExecutor(
            llm=self.llm.to_runtime(),
            threshold=self.threshold,
            initial_user_prompt=self.initial_user_prompt,
            initial_system_prompt=self.initial_system_prompt,
            max_key_iterations=self.max_key_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt,
            tuple_system_prompt =self.tuple_system_prompt,
            tuple_user_prompt=self.tuple_user_prompt,
            scan_confidence_system_prompt=self.scan_confidence_system_prompt,
            scan_confidence_user_prompt=self.scan_confidence_user_prompt,
            filter_confidence_system_prompt=self.filter_confidence_system_prompt,
            filter_confidence_user_prompt=self.filter_confidence_user_prompt
        )
