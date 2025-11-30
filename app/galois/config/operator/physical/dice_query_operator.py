from typing import Tuple, List, Any, Optional, Union, Literal

from pydantic import BaseModel, Field

from app.galois.config.operator.physical.json_mode_operator import JsonModeOperatorConfig
from app.galois.config.operator.physical.structured_output_operator import StructuredOutputOperatorConfig
from app.galois.query_executors.operators.physical.dice_query_operator import DiceOperator
from app.galois.query_executors.operators.physical.json_mode_operator import JsonModeOperator
from app.galois.query_executors.operators.physical.structured_output_operator import StructuredOutputOperator
from app.galois.query_executors.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from app.galois.requests.query_request import QueryRequest


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class DiceOperatorConfig:
    kind: Literal['dice']
    knowledge_exploration_user_prompt: str
    knowledge_exploration_system_prompt: str
    user_prompt: Optional[str]
    system_prompt: Optional[str]
    knowledge_exploration_operator: Union[JsonModeOperatorConfig, StructuredOutputOperatorConfig]
    child_operator: Union[JsonModeOperatorConfig, StructuredOutputOperatorConfig]

    def to_runtime(self):
        return DiceOperator(self.knowledge_exploration_user_prompt, self.knowledge_exploration_system_prompt,
                            self.user_prompt, self.system_prompt, self.knowledge_exploration_operator.to_runtime(),
                            self.child_operator.to_runtime())
