from typing import Optional, Literal, Union

from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.operators.physical.structured_output_operator import StructuredOutputOperator
from pydantic import BaseModel, Field

from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig


class StructuredOutputOperatorConfig(BaseModel):
    kind: Literal['structured-output']
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    llm: Union[
        StructuredOutputLLMConfig,
        IBMStructuredOutputLLMConfig,
    ] = Field(discriminator="kind")

    def to_runtime(self):
        return StructuredOutputOperator(self.llm.to_runtime(), self.system_prompt, self.user_prompt)
