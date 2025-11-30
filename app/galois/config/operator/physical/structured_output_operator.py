from typing import Optional, Literal

from app.galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from app.galois.llm.json_mode_llm import JsonModeLLM
from app.galois.query_executors.operators.physical.structured_output_operator import StructuredOutputOperator


class StructuredOutputOperatorConfig:
    kind: Literal['structured-output']
    system_prompt: Optional[str]
    user_prompt: Optional[str]
    llm: StructuredOutputLLMConfig

    def to_runtime(self):
        return StructuredOutputOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
