# galois/config/operator/logical/join_breaker_operator_config.py

from typing import Union, Literal

from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.join_breaker_operator import JoinBreakerOperator
from galois.config.operator.logical.condition_confidence_estimator_operator_config import ConditionConfidenceEstimatorOperatorConfig
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig
from pydantic import BaseModel, Field



class JoinBreakerOperatorConfig(BaseModel):
    kind: Literal["join-breaker"]
    child_operator: Union[
        KeyScanOperatorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
        ConditionConfidenceEstimatorOperatorConfig,
        TableScanOperatorConfig
    ] = Field(discriminator='kind')

    def to_runtime(self):
        return JoinBreakerOperator(self.child_operator.to_runtime())
