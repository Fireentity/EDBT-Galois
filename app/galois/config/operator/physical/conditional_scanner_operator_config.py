from typing import Literal, Union

from pydantic import BaseModel, Field

from galois.config.llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from galois.config.llm.structured_output_llm_config import StructuredOutputLLMConfig
from galois.config.operator.physical.key_scan_operator_config import KeyScanOperatorConfig
from galois.config.operator.physical.table_scan_operator_config import TableScanOperatorConfig


class ConditionalScannerOperatorConfig(BaseModel):
    kind: Literal['conditional-scanner']

    # LLM used for confidence estimation
    routing_llm: Union[
        StructuredOutputLLMConfig,
        IBMStructuredOutputLLMConfig
    ] = Field(discriminator='kind')

    # Prompts used to compute the confidence score
    scan_confidence_system_prompt: str = (
        "You are a database optimizer. Estimate the confidence (score between 0 and 100) "
        "that you can retrieve ALL primary keys for this query without hallucinations."
    )
    scan_confidence_user_prompt: str = (
        "Query: {QUERY}\n"
        "Schema: {DB_DESCRIPTION}\n\n"
        "Provide the confidence score."
    )

    threshold: float = 0.6

    # Operator used when confidence is above threshold
    high_confidence_operator: Union[
        TableScanOperatorConfig,
        KeyScanOperatorConfig,
    ] = Field(discriminator='kind')

    # Operator used when confidence is below threshold
    low_confidence_operator: Union[
        TableScanOperatorConfig,
        KeyScanOperatorConfig,
    ] = Field(discriminator='kind')

    def to_runtime(self):
        from galois.operators.physical.conditional_scanner_operator import ConditionalScannerOperator

        return ConditionalScannerOperator(
            routing_llm=self.routing_llm.to_runtime(),
            scan_confidence_system_prompt=self.scan_confidence_system_prompt,
            scan_confidence_user_prompt=self.scan_confidence_user_prompt,
            threshold=self.threshold,
            high_confidence_operator=self.high_confidence_operator.to_runtime(),
            low_confidence_operator=self.low_confidence_operator.to_runtime()
        )
