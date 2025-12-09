from typing import Literal, Union
from pydantic import BaseModel, Field

from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig

from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.structured_output_operator_config import StructuredOutputOperatorConfig
from galois.config.operator.physical.json_mode_operator_config import JsonModeOperatorConfig
from galois.config.operator.physical.dice_operator_config import DiceOperatorConfig
from galois.config.operator.logical.join_breaker_operator_config import JoinBreakerOperatorConfig


class PhysicalRouterOperatorConfig(BaseModel):
    kind: Literal['physical-router']

    # LLM used for confidence estimation
    routing_llm: Union[
        StructuredOutputLLMConfig,
        IBMStructuredOutputLLMConfig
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

    # Operator used when confidence is above threshold
    high_confidence_operator: Union[
        KeyScanOperatorConfig,
        StructuredOutputOperatorConfig,
        JsonModeOperatorConfig,
        DiceOperatorConfig,
        JoinBreakerOperatorConfig
    ] = Field(discriminator='kind')

    # Operator used when confidence is below threshold
    low_confidence_operator: Union[
        KeyScanOperatorConfig,
        StructuredOutputOperatorConfig,
        JsonModeOperatorConfig,
        DiceOperatorConfig,
        JoinBreakerOperatorConfig
    ] = Field(discriminator='kind')

    def to_runtime(self):
        from galois.operators.logical.physical_router_operator import PhysicalRouterOperator

        return PhysicalRouterOperator(
            routing_llm=self.routing_llm.to_runtime(),
            system_prompt=self.system_prompt,
            user_prompt=self.user_prompt,
            threshold=self.threshold,
            high_confidence_operator=self.high_confidence_operator.to_runtime(),
            low_confidence_operator=self.low_confidence_operator.to_runtime()
        )
