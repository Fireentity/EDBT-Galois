from string import Template
from typing import Tuple, List, Optional, Union
import logging

from pydantic import BaseModel, Field
from sqlglot import parse_one, exp

from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from galois.llm.structured_output_llm import StructuredOutputLLM
from galois.llm.ibm_structured_output_llm import StructuredOutputIBMLLM

logger = logging.getLogger(__name__)


class ConfidenceItem(BaseModel):
    confidence_score: int = Field(..., ge=0, le=100)


class ConditionalScannerOperator(Operator):
    def __init__(
            self,
            routing_llm: Union[StructuredOutputLLM, StructuredOutputIBMLLM],
            scan_confidence_system_prompt: str,
            scan_confidence_user_prompt: str,
            threshold: float,
            high_confidence_operator: Operator,
            low_confidence_operator: Operator
    ):
        self.routing_llm = routing_llm
        self.scan_confidence_system_prompt = scan_confidence_system_prompt
        self.scan_confidence_user_prompt = scan_confidence_user_prompt
        self.threshold = threshold
        self.high_confidence_op = high_confidence_operator
        self.low_confidence_op = low_confidence_operator
        self.ResultModel = ConfidenceItem

    def _calculate_confidence(self, query: str, db_desc: str) -> Tuple[float, int]:
        try:
            ctx = {"QUERY": query, "DB_DESCRIPTION": db_desc}

            response, tokens = self.routing_llm.send_query(
                user_prompt=Template(self.scan_confidence_user_prompt).safe_substitute(ctx),
                system_prompt=Template(self.scan_confidence_system_prompt).safe_substitute(ctx),
                result_model=self.ResultModel,
                validation_result_model=self.ResultModel
            )

            raw = 0
            if hasattr(response, "confidence_score"):
                raw = response.confidence_score

            # Normalize 0-100 to 0.0-1.0
            score = max(0.0, min(1.0, raw / 100.0))

            logger.info(f"Physical Confidence: raw={raw}, final={score:.4f}")

            return score, tokens

        except Exception as e:
            logger.warning(f"Confidence estimation error: {e}. Defaulting to 0.0")
            return 0.0, 0

    def execute(
            self,
            connection,
            query_request: QueryRequest,
            user_prompt: Optional[str] = None,
            system_prompt: Optional[str] = None
    ) -> Tuple[List[BaseModel], int]:
        total_tokens = 0

        score, calc_tokens = self._calculate_confidence(
            query_request.query,
            query_request.db_description.model_dump_json()
        )
        total_tokens += calc_tokens

        if score > self.threshold:
            logger.info(f"Routing to High Confidence Operator (Score: {score:.2f} > {self.threshold})")
            op = self.high_confidence_op
        else:
            logger.info(f"Routing to Low Confidence Operator (Score: {score:.2f} <= {self.threshold})")
            op = self.low_confidence_op

        llm_results, op_tokens = op.execute(
            connection,
            query_request,
            user_prompt,
            system_prompt
        )
        total_tokens += op_tokens

        return llm_results, total_tokens