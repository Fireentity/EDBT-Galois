from typing import Tuple, List, Any, Optional, Union, Literal

from pydantic import BaseModel, Field

from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.requests.query_request import QueryRequest
from galois.operators.physical.dice_operator import DiceOperator


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class DiceOperatorConfig(BaseModel):
    kind: Literal['dice']
    knowledge_exploration_user_prompt: str
    knowledge_exploration_system_prompt: str
    user_prompt: Optional[str]
    system_prompt: Optional[str]
    knowledge_exploration_operator: Union[JsonModeOperatorConfig, StructuredOutputOperatorConfig] = Field(discriminator='kind')
    child_operator: Union[JsonModeOperatorConfig, StructuredOutputOperatorConfig] = Field(discriminator='kind')

    def to_runtime(self):
        return DiceOperator(self.knowledge_exploration_user_prompt, self.knowledge_exploration_system_prompt,
                            self.user_prompt, self.system_prompt, self.knowledge_exploration_operator.to_runtime(),
                            self.child_operator.to_runtime())
