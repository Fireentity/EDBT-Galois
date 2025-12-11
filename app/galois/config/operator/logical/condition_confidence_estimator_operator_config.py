# galois/config/operator/logical/conditional_pushdown_operator_config.py

from typing import Union, Literal
from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.plain_query_operator_config import PlainOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.operators.logical.condition_confidence_estimator_operator import ConditionConfidenceEstimatorOperator
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig
from galois.config.operator.physical.physical_router_operator_config import PhysicalRouterOperatorConfig

from pydantic import BaseModel, Field



class ConditionConfidenceEstimatorOperatorConfig(BaseModel):
    kind: Literal["condition-confidence-estimator"]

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
        PhysicalRouterOperatorConfig
    ] = Field(discriminator='kind')

    system_prompt: str = (
        "You are evaluating whether you can accurately populate data for a SQL query based on your internal knowledge."
    )
    user_prompt: str = (
        "Query: $QUERY\n"
        "Schema: $DB_DESCRIPTION\n"
        "WHERE Condition: $CONDITION\n"
        "Determine your confidence (a number from 0 to 100) in returning accurate, factual data if this condition is included in the WHERE clause. When deciding the score, consider:"
        "How complete is your knowledge about the entities and attributes used in this condition?"
        "How precisely can you provide factual values that satisfy this condition?"
        "How likely is it that you can return all and only the correct rows that match this condition?"
    )

    threshold: float = 0.6

    def to_runtime(self):
        return ConditionConfidenceEstimatorOperator(
            self.estimator_llm.to_runtime(),
            self.system_prompt,
            self.user_prompt,
            self.threshold,
            self.child_operator.to_runtime()
        )
