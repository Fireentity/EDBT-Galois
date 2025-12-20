from typing import Optional, Literal, Union

from galois.config import IBMJsonModeLLMConfig
from galois.config.llm.json_mode_llm_config import JsonModeLLMConfig
from galois.operators.physical.json_mode_operator import JsonModeOperator
from pydantic import BaseModel, Field


class JsonModeOperatorConfig(BaseModel):
    kind: Literal['json-mode']
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    llm: Union[
        JsonModeLLMConfig,
        IBMJsonModeLLMConfig
    ] = Field(discriminator='kind')

    def to_runtime(self):
        return JsonModeOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
