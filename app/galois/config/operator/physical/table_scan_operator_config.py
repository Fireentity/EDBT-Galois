# galois/config/operator/physical/table_scan_operator_config.py

from typing import Union, Literal
import logging
from pydantic import BaseModel, Field

from galois.config.operator.physical.dice_operator_config import DiceOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.physical.table_scan_operator import TableScanOperator

logger = logging.getLogger(__name__)


class TableScanOperatorConfig(BaseModel):
    kind: Literal["table-scan"]
    tuple_operator: Union[
        DiceOperatorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig
    ] = Field(discriminator='kind')
    initial_system_prompt: str
    initial_user_prompt: str
    max_iterations: int = 5
    continuation_user_prompt: str
    continuation_system_prompt: str

    def to_runtime(self):
        return TableScanOperator(
            tuple_operator=self.tuple_operator.to_runtime(),
            initial_system_prompt=self.initial_system_prompt,
            initial_user_prompt=self.initial_user_prompt,
            max_iterations=self.max_iterations,
            continuation_user_prompt=self.continuation_user_prompt,
            continuation_system_prompt=self.continuation_system_prompt,
        )
