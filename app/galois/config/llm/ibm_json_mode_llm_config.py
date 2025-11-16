from typing import Literal, Optional
from pydantic import BaseModel
from ...llm.ibm_json_mode_llm import JsonModeIBMLLM, WatsonxModel


class IBMJsonModeLLMConfig(BaseModel):
    kind: Literal['ibm-json-mode']
    api_key: str
    temperature: float
    system_prompt: str
    user_prompt: str
    model: WatsonxModel
    url: str = "https://us-south.ml.cloud.ibm.com"
    project_id: Optional[str] = None
    max_tokens: Optional[int] = None
    min_tokens: Optional[int] = 1
    repetition_penalty: Optional[float] = 1.0

    def to_runtime(self) -> JsonModeIBMLLM:
        return JsonModeIBMLLM(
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
