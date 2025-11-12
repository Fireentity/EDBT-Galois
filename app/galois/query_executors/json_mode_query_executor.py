from typing import List, Tuple, Any, Dict

from ..llm.json_mode_llm import JsonModeLLM
from ..requests.query_request import QueryRequest
from ..query_executors.query_executor import QueryExecutor
from pydantic import BaseModel, create_model, Field, ConfigDict

class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results")

class JsonModeQueryExecutor(QueryExecutor):
    def __init__(self, llm: JsonModeLLM):
        self.llm = llm

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        return self.llm.send_query(
            query_request.query,
            query_request.db_description,
            ResponseModel
        )
