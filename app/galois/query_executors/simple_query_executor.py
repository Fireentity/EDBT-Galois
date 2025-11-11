from typing import List, Tuple, Any, Dict

from ..llm.large_language_model import LargeLanguageModel
from ..requests.query_request import QueryRequest
from ..query_executors.query_executor import QueryExecutor
from pydantic import BaseModel, create_model, Field, ConfigDict

class ResponseModel(BaseModel):
    results: List[Any]

class SimpleQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query_request: QueryRequest) -> Tuple[str, int]:
        return self.llm.send_json_mode_query(
            query_request.query,
            query_request.db_description,
            ResponseModel
        )
