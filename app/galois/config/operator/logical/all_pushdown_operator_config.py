from typing import Union, Literal

from galois.config.operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.all_pushdown_operator import AllPushdownOperator
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig

from pydantic import BaseModel, Field



class AllPushdownOperatorConfig(BaseModel):
    kind: Literal["all-pushdown"]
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
        return AllPushdownOperator(self.child_operator.to_runtime())
