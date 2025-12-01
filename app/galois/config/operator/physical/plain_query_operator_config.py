from typing import Optional, Literal

from galois.config.llm.json_mode_llm_config import JsonModeLLMConfig
from galois.operators.physical.plain_query_operator import PlainOperator
from pydantic import BaseModel


class PlainOperatorConfig(BaseModel):
    kind: Literal['plain']
    system_prompt: Optional[str]
    user_prompt: Optional[str]
    llm: JsonModeLLMConfig

    def to_runtime(self):
        return PlainOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
