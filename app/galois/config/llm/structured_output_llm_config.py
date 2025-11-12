from abc import ABC
from typing import Literal

from ...llm.structured_output_llm import StructuredOutputLLM, StructuredOutputModel
from pydantic import BaseModel


class StructuredOutputLLMConfig(BaseModel, ABC):
    kind: Literal['structured-output-generic']
    api_key: str
    temperature: float
    system_prompt: str
    user_prompt: str
    model: StructuredOutputModel

    def to_runtime(self) -> StructuredOutputLLM:
        return StructuredOutputLLM(api_key=self.api_key,
                           temperature=self.temperature,
                           system_prompt=self.system_prompt,
                           user_prompt=self.user_prompt,
                           model=self.model)
