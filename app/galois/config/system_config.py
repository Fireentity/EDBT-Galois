# galois/config/system_config.py

from pydantic import BaseModel, Field
from typing import Union

from .operator.logical.all_pushdown_operator_config import AllPushdownOperatorConfig
from .operator.logical.condition_confidence_estimator_operator_config import ConditionConfidenceEstimatorOperatorConfig
from .operator.logical.conditional_pushdown_operator_config import ConditionalPushdownOperatorConfig
from .operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig
from .operator.logical.no_pushdown_operator_config import NoPushdownOperatorConfig
from .operator.physical.dice_operator_config import DiceOperatorConfig
from .operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from .operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from .operator.logical.no_pushdown_operator_config import NoPushdownOperatorConfig
from .operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig
from .operator.logical.physical_router_operator_config import PhysicalRouterOperatorConfig
from .operator.physical.table_scan_operator_config import TableScanOperatorConfig
from .operator.physical.plain_query_operator_config import PlainOperatorConfig
from .operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig


class SystemConfig(BaseModel):
    """
    Top-level system configuration.

    `query_executor` is a discriminated union on `kind` over all root operator
    configurations. Each variant must implement `to_runtime()`, which returns
    the concrete runtime pipeline/operator used by the server.
    """
    operator: Union[
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
        DiceOperatorConfig,
        KeyScanOperatorConfig,
        NoPushdownOperatorConfig,
        AllPushdownOperatorConfig,
        JoinBreakerOperatorConfig,
        ConditionalPushdownOperatorConfig,
        ConditionConfidenceEstimatorOperatorConfig,
        TableScanOperatorConfig
        PhysicalRouterOperatorConfig

    ] = Field(discriminator="kind")
