import logging
from typing import Tuple, List, Any, Optional, Union
from pydantic import BaseModel, Field
from sqlglot import parse_one, exp
import sqlglot
from sqlglot.optimizer.qualify import qualify

from app.galois.config.operator.physical.dice_query_operator import DiceOperatorConfig
from app.galois.config.operator.physical.json_mode_operator import JsonModeOperatorConfig
from app.galois.config.operator.physical.structured_output_operator import StructuredOutputOperatorConfig
from app.galois.query_executors.operators.physical.dice_query_operator import DiceOperator
from app.galois.query_executors.operators.physical.json_mode_operator import JsonModeOperator
from app.galois.query_executors.operators.physical.structured_output_operator import StructuredOutputOperator
from app.galois.query_executors.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from app.galois.query_executors.operators.operator import Operator
from app.galois.requests.query_request import QueryRequest

logger = logging.getLogger(__name__)


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class KeyScanOperatorConfig:
    key_operator: Union[DiceOperatorConfig, JsonModeOperatorConfig, StructuredOutputOperatorConfig]
    tuple_operator: Union[DiceOperatorConfig, JsonModeOperatorConfig, StructuredOutputOperatorConfig]
    tuple_system_prompt: str
    tuple_user_prompt: str

    def to_runtime(self):
        pass
