import logging
import math
from typing import Tuple, List, Optional

from pydantic import BaseModel, Field
from sqlglot import parse_one, exp

from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from galois.llm.structured_output_llm import StructuredOutputLLM

logger = logging.getLogger(__name__)


class ConfidenceItem(BaseModel):
    confidence_score: int = Field(..., ge=0, le=100)


class ConfidenceResultWrapper(BaseModel):
    results: List[ConfidenceItem]


class PhysicalRouterOperator(Operator):
    def __init__(
            self,
            routing_llm: StructuredOutputLLM,
            system_prompt: str,
            user_prompt: str,
            threshold: float,
            high_confidence_operator: Operator,
            low_confidence_operator: Operator
    ):
        self.routing_llm = routing_llm
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.threshold = threshold
        self.high_confidence_op = high_confidence_operator
        self.low_confidence_op = low_confidence_operator
        self.ResultModel = ConfidenceResultWrapper

    def _calculate_confidence(self, query: str, db_desc: str) -> float:
        try:
            ctx = {"QUERY": query, "DB_DESCRIPTION": db_desc}

            response_list, _ = self.routing_llm.send_query(
                user_prompt=self.user_prompt.format(**ctx),
                system_prompt=self.system_prompt.format(**ctx),
                result_model=self.ResultModel,
                validation_result_model=self.ResultModel
            )

            raw = 0
            if response_list and isinstance(response_list, list):
                item = response_list[0]
                if isinstance(item, dict):
                    raw = item.get("confidence_score", 0)
                elif hasattr(item, "confidence_score"):
                    raw = item.confidence_score

            score = max(0.0, min(1.0, raw / 100.0))

            parsed = parse_one(query)
            select = parsed.find(exp.Select)
            n = len(select.expressions) if select else 1
            final_score = score ** max(n, 1)

            logger.info(
                f"ConfidenceCalc: raw={raw}, norm={score:.2f}, n={n}, final={final_score:.4f}"
            )

            return final_score

        except Exception:
            logger.warning("Confidence estimation error. Defaulting to 0.0")
            return 0.0

    def execute(
            self,
            connection,
            query_request: QueryRequest,
            user_prompt: Optional[str] = None,
            system_prompt: Optional[str] = None
    ) -> Tuple[List[BaseModel], int]:

        score = self._calculate_confidence(
            query_request.query,
            query_request.db_description.model_dump_json()
        )

        if score > self.threshold:
            op = self.high_confidence_op
        else:
            op = self.low_confidence_op

        return op.execute(
            connection,
            query_request,
            user_prompt,
            system_prompt
        )
