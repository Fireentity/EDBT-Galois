from typing import Optional, Literal

from app.galois.config.llm.json_mode_llm_config import JsonModeLLMConfig
from app.galois.query_executors.operators.physical.plain_query_operator import PlainOperator


class PlainOperatorConfig:
    kind: Literal['plain']
    system_prompt: Optional[str]
    user_prompt: Optional[str]
    llm: JsonModeLLMConfig

    def to_runtime(self):
        return PlainOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
