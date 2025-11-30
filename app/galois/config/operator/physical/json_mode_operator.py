from typing import Optional, Literal

from app.galois.config.llm.json_mode_llm_config import JsonModeLLMConfig
from app.galois.query_executors.operators.physical.json_mode_operator import JsonModeOperator


class JsonModeOperatorConfig:
    kind: Literal['json-mode']
    system_prompt: Optional[str]
    user_prompt: Optional[str]
    llm: JsonModeLLMConfig

    def to_runtime(self):
        return JsonModeOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
