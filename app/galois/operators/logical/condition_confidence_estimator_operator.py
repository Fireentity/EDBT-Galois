import uuid
from typing import Tuple, List, Optional, Dict, Any

import duckdb
import sqlglot
import logging
from pydantic import BaseModel
from sqlglot import exp, parse_one
from sqlglot.optimizer.qualify import qualify

from galois.operators.mixin.sql_manipulator_mixin import SQLManipulatorMixin
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from galois.operators.operator import Operator
from galois.requests.query_request import QueryRequest

logger = logging.getLogger(__name__)


class ConditionConfidenceEstimatorOperator(Operator, SQLManipulatorMixin, SQLToJSONSchemaMixin):

    def __init__(self, child_operator: Operator):
        self.child_operator = child_operator

    def execute(
        self,
        connection,
        query_request: QueryRequest,
        user_prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
         ) -> Tuple[List[BaseModel], int]:

        original_sql = query_request.query

        #reformat the query, remove some where conditions and keep some

        total_tokens = 0



        llm_results, tokens = self.child_operator.execute(connection, query_request.model_copy(update={'query': original_sql}))

        total_tokens += tokens
        return llm_results, total_tokens
