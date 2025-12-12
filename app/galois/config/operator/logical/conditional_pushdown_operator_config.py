from typing import Union, Literal
from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.conditional_scanner_operator_config import ConditionalScannerOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.conditional_pushdown_operator import ConditionalPushdownOperator
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig

from pydantic import BaseModel, Field



class ConditionalPushdownOperatorConfig(BaseModel):
    kind: Literal["conditional-pushdown"]

    estimator_llm: Union[
        StructuredOutputLLMConfig,
        IBMStructuredOutputLLMConfig
    ] = Field(discriminator='kind')

    child_operator: Union[
        KeyScanOperatorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
        TableScanOperatorConfig,
        ConditionalScannerOperatorConfig
    ] = Field(discriminator='kind')

    filter_confidence_system_prompt: str
    filter_confidence_user_prompt: str
    threshold: float = 0.6

    def to_runtime(self):
        return ConditionalPushdownOperator(
            self.estimator_llm.to_runtime(),
            self.filter_confidence_system_prompt,
            self.filter_confidence_user_prompt,
            self.threshold,
            self.child_operator.to_runtime()
        )
