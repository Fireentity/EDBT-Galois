# galois/operators/logical/condition_confidence_estimator_operator.py

import uuid
from typing import Tuple, List, Optional, Dict, Any
import logging

import duckdb
import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp, parse_one
from sqlglot.optimizer.qualify import qualify

from galois.operators.mixin.sql_manipulator_mixin import SQLManipulatorMixin
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest
from galois.llm.structured_output_llm import StructuredOutputLLM
from galois.parser.sql_parser import extract_and_conditions, rebuild_query_with_conditions

logger = logging.getLogger(__name__)


class ConditionConfidence(BaseModel):
    """Confidence score for a single WHERE condition."""
    confidence_score: int = Field(..., ge=0, le=100)


class ConditionConfidenceEstimatorOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):

    def __init__(
            self,
            estimator_llm: StructuredOutputLLM,
            system_prompt: str,
            user_prompt: str,
            threshold: float,
            child_operator: Operator
    ):
        self.estimator_llm = estimator_llm
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.threshold = threshold
        self.child_operator = child_operator
        self.ConfidenceResultModel = ConditionConfidence

    def _estimate_single_condition_confidence(
            self,
            condition: exp.Expression,
            query: str,
            db_desc: str
    ) -> Tuple[float, int]:
        """
        Query the LLM to estimate confidence score for a single WHERE condition.

        Args:
            condition: sqlglot Expression object representing a WHERE condition
            query: Original SQL query string
            db_desc: Database description JSON

        Returns:
            Tuple of (normalized_score, tokens) where score is between 0.0-1.0
        """
        condition_str = condition.sql()

        ctx = {
            "QUERY": query,
            "DB_DESCRIPTION": db_desc,
            "CONDITION": condition_str
        }

        response, tokens = self.estimator_llm.send_query(
            user_prompt=self.user_prompt.format(**ctx),
            system_prompt=self.system_prompt.format(**ctx),
            result_model=self.ConfidenceResultModel,
            validation_result_model=self.ConfidenceResultModel
        )

        logger.info(f"Response type: {type(response)}")
        logger.info(f"Response value: {response}")
        logger.info(f"Response is list: {isinstance(response, list)}")
        if response:
            logger.info(f"Response has confidence_score attr: {hasattr(response, 'confidence_score')}")

        raw_score = 0
        if isinstance(response, list) and response:
            raw_score = response[0].confidence_score
            logger.info(f"Raw score: {raw_score}")
        elif hasattr(response, "confidence_score"):
            raw_score = response.confidence_score
            logger.info(f"Raw score: {raw_score}")

        normalized_score = max(0.0, min(1.0, raw_score / 100.0))

        logger.info(f"Condition '{condition_str}' confidence: {normalized_score:.4f}")

        return normalized_score, tokens

    def _estimate_all_condition_confidences(
            self,
            conditions: List[exp.Expression],
            query: str,
            db_desc: str
    ) -> Tuple[Dict[str, float], int]:
        """
        Call the LLM once for each condition and store the scores.

        Args:
            conditions: List of sqlglot Expression objects representing WHERE conditions
            query: Original SQL query string
            db_desc: Database description JSON

        Returns:
            Tuple of (confidence_map, total_tokens) where confidence_map maps
            condition string to normalized confidence score (0.0-1.0)
        """
        confidence_map = {}
        total_tokens = 0

        for condition in conditions:
            condition_str = condition.sql()
            score, tokens = self._estimate_single_condition_confidence(condition, query, db_desc)
            confidence_map[condition_str] = score
            total_tokens += tokens

        return confidence_map, total_tokens

    def _filter_conditions_by_threshold(
            self,
            conditions: List[exp.Expression],
            confidence_map: Dict[str, float]
    ) -> List[exp.Expression]:
        """
        Filter conditions based on confidence threshold.

        Args:
            conditions: List of sqlglot Expression objects
            confidence_map: Map of condition string to confidence score

        Returns:
            List of Expression objects that meet or exceed the threshold
        """
        high_confidence_conditions = []

        for condition in conditions:
            condition_str = condition.sql()
            score = confidence_map.get(condition_str, 0.0)

            if score >= self.threshold:
                high_confidence_conditions.append(condition)
                logger.info(f"KEEP condition '{condition_str}' (score: {score:.4f} >= {self.threshold})")
            else:
                logger.info(f"DROP condition '{condition_str}' (score: {score:.4f} < {self.threshold})")

        return high_confidence_conditions

    def execute(
            self,
            connection,
            query_request: QueryRequest,
            user_prompt: Optional[str] = None,
            system_prompt: Optional[str] = None,
    ) -> Tuple[List[BaseModel], int]:

        original_sql = query_request.query
        total_tokens = 0

        conditions = extract_and_conditions(original_sql, dialect="duckdb")

        if not conditions:
            logger.info("No WHERE conditions to evaluate. Passing query through.")
            llm_results, tokens = self.child_operator.execute(
                connection,
                query_request
            )
            total_tokens += tokens
            return llm_results, total_tokens

        confidence_map, tokens = self._estimate_all_condition_confidences(
            conditions,
            original_sql,
            query_request.db_description.model_dump_json()
        )
        total_tokens += tokens

        high_confidence_conditions = self._filter_conditions_by_threshold(
            conditions,
            confidence_map
        )

        modified_sql = rebuild_query_with_conditions(
            original_sql,
            high_confidence_conditions,
            dialect="duckdb"
        )

        logger.info(f"Original query: {original_sql}")
        logger.info(f"Modified query: {modified_sql}")

        llm_results, tokens = self.child_operator.execute(
            connection,
            query_request.model_copy(update={'query': modified_sql})
        )
        total_tokens += tokens

        return llm_results, total_tokens
