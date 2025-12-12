from typing import Union

from pydantic import BaseModel, Field

from .operator.logical.conditional_pushdown_operator_config import ConditionalPushdownOperatorConfig
from .operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig
from .operator.logical.no_pushdown_operator_config import NoPushdownOperatorConfig
from .operator.physical.dice_operator_config import DiceOperatorConfig
from .operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from .operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from .operator.physical.conditional_scanner_operator_config import ConditionalScannerOperatorConfig
from .operator.physical.plain_query_operator_config import PlainOperatorConfig
from .operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from .operator.physical.table_scan_operator_config import TableScanOperatorConfig
from .query_executors.galois_a_query_executor_config import GaloisAQueryExecutorConfig
from .query_executors.galois_f_query_executor_config import GaloisFQueryExecutorConfig
from .query_executors.galois_s_query_executor_config import GaloisSQueryExecutorConfig
from .query_executors.galois_wo_query_executor_config import GaloisWOQueryExecutorConfig


class SystemConfig(BaseModel):
    """
    Top-level system configuration.

    `query_executor` is a discriminated union on `kind` over all root operator
    configurations. Each variant must implement `to_runtime()`, which returns
    the concrete runtime pipeline/operator used by the server.
    """
    pipeline: Union[
        GaloisFQueryExecutorConfig,
        GaloisSQueryExecutorConfig,
        GaloisAQueryExecutorConfig,
        GaloisWOQueryExecutorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
        DiceOperatorConfig,
        KeyScanOperatorConfig,
        NoPushdownOperatorConfig,
        JoinBreakerOperatorConfig,
        ConditionalPushdownOperatorConfig,
        TableScanOperatorConfig,
        ConditionalScannerOperatorConfig
    ] = Field(discriminator="kind")
