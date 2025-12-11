# galois/config/operator/logical/no_pushdown_operator_config.py

from typing import Union, Literal

from galois.config.operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.no_pushdown_operator import NoPushdownOperator
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig
from pydantic import BaseModel, Field



class NoPushdownOperatorConfig(BaseModel):
    kind: Literal["no-pushdown"]
    child_operator: Union[
        JoinBreakerOperatorConfig,
        KeyScanOperatorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
        TableScanOperatorConfig
    ] = Field(discriminator='kind')

    def to_runtime(self):
        # Wrap the *runtime* child operator
        return NoPushdownOperator(self.child_operator.to_runtime())
