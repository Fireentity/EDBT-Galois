from typing import Union

from app.galois.config.operator.physical.json_mode_operator import JsonModeOperatorConfig
from app.galois.config.operator.physical.plain_query_operator import PlainOperatorConfig
from app.galois.config.operator.physical.structured_output_operator import StructuredOutputOperatorConfig
from app.galois.query_executors.operators.logical.no_pushdown_operator import NoPushdownOperator


class NoPushdownOperatorConfig:
    child_operator: Union[JsonModeOperatorConfig, StructuredOutputOperatorConfig, PlainOperatorConfig]

    def to_runtime(self):
        return NoPushdownOperator(self.child_operator)
