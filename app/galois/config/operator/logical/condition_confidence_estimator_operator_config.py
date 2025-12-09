# galois/config/operator/logical/conditional_pushdown_operator_config.py

from typing import Union, Literal
from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.condition_confidence_estimator_operator import ConditionConfidenceEstimatorOperator

from pydantic import BaseModel, Field


class ConditionConfidenceEstimatorOperatorConfig(BaseModel):
    kind: Literal["condition-confidence-estimator"]

    routing_llm: Union[
        StructuredOutputLLMConfig,
        IBMStructuredOutputLLMConfig
    ] = Field(discriminator='kind')

    child_operator: Union[
        KeyScanOperatorConfig,
        JsonModeOperatorConfig,
        StructuredOutputOperatorConfig,
        PlainOperatorConfig,
    ] = Field(discriminator='kind')


    # Prompts used to compute the confidence score
    system_prompt: str = (
        "You are a database optimizer. Estimate the confidence (score between 0 and 100) "
        "that you can retrieve ALL primary keys for this query without hallucinations."
    )
    user_prompt: str = (
        "Query: {QUERY}\n"
        "Schema: {DB_DESCRIPTION}\n\n"
        "Provide the confidence score."
    )

    threshold: float = 0.6

    def to_runtime(self):
        return ConditionConfidenceEstimatorOperator(
            self.routing_llm.to_runtime(),
            self.system_prompt,
            self.user_prompt,
            self.threshold,
            self.child_operator.to_runtime())
