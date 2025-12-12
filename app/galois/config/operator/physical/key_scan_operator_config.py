from typing import List, Any, Union, Literal
import logging

from pydantic import BaseModel, Field

from galois.config.operator.physical.dice_operator_config import DiceOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.physical.key_scan_operator import KeyScanOperator

logger = logging.getLogger(__name__)


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class KeyScanOperatorConfig(BaseModel):
    kind: Literal["key-scan"]
    key_operator: Union[DiceOperatorConfig, JsonModeOperatorConfig, StructuredOutputOperatorConfig] = Field(discriminator='kind')
    tuple_operator: Union[DiceOperatorConfig, JsonModeOperatorConfig, StructuredOutputOperatorConfig] = Field(discriminator='kind')
    tuple_system_prompt: str
    tuple_user_prompt: str
    initial_system_prompt: str
    initial_user_prompt: str
    max_key_iterations: int = 5
    continuation_user_prompt: str
    continuation_system_prompt: str

    def to_runtime(self):
        return KeyScanOperator(
            key_operator=self.key_operator.to_runtime(),
            tuple_operator=self.tuple_operator.to_runtime(),
            tuple_system_prompt=self.tuple_system_prompt,
            tuple_user_prompt=self.tuple_user_prompt,
            initial_system_prompt=self.initial_system_prompt,
            initial_user_prompt=self.initial_user_prompt,
            max_key_iterations=self.max_key_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt,
        )
