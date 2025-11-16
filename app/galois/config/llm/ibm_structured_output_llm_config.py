from typing import Literal, Optional
from pydantic import BaseModel
from ...llm.ibm_structured_output_llm import StructuredOutputIBMLLM, WatsonxModel


class IBMStructuredOutputLLMConfig(BaseModel):
    kind: Literal['ibm-structured-output']
    api_key: str
    temperature: float
    system_prompt: str
    user_prompt: str
    model: WatsonxModel
    url: str = "https://us-south.ml.cloud.ibm.com"
    project_id: str
    max_tokens: int
    min_tokens: Optional[int] = 1
    repetition_penalty: Optional[float] = 1.0

    def to_runtime(self) -> StructuredOutputIBMLLM:
        return StructuredOutputIBMLLM(
            api_key=self.api_key,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            user_prompt=self.user_prompt,
            model=self.model,
            url=self.url,
            project_id=self.project_id,
            max_tokens=self.max_tokens,
            min_tokens=self.min_tokens,
            repetition_penalty=self.repetition_penalty,
        )
