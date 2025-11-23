from abc import ABC
from typing import Literal, Optional
from ...llm.structured_output_llm import StructuredOutputLLM, StructuredOutputModel
from pydantic import BaseModel


class StructuredOutputLLMConfig(BaseModel, ABC):
    kind: Literal['structured-output-generic']
    api_key: str
    temperature: float
    model: StructuredOutputModel
    max_tokens: Optional[int] = None
    min_tokens: Optional[int] = None
    frequency_penalty: Optional[float] = None

    def to_runtime(self) -> StructuredOutputLLM:
        return StructuredOutputLLM(
            api_key=self.api_key,
            temperature=self.temperature,
            model=self.model,
            max_tokens=self.max_tokens,
            min_tokens=self.min_tokens,
            frequency_penalty=self.frequency_penalty,
        )
