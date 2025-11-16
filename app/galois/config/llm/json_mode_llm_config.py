from typing import Literal, Optional
from ...llm.json_mode_llm import JsonModeLLM, JsonModeModel
from pydantic import BaseModel

class JsonModeLLMConfig(BaseModel):
    kind: Literal['json-mode-generic']
    api_key: str
    temperature: float
    system_prompt: str
    user_prompt: str
    model: JsonModeModel
    max_tokens: Optional[int] = None
    min_tokens: Optional[int] = None
    frequency_penalty: Optional[float] = None

    def to_runtime(self) -> JsonModeLLM:
        return JsonModeLLM(
            api_key=self.api_key,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            user_prompt=self.user_prompt,
            model=self.model,
            max_tokens=self.max_tokens,
            min_tokens=self.min_tokens,
            frequency_penalty=self.frequency_penalty,
        )
