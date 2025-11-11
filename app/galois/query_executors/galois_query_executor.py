from typing import Tuple, Dict, Any, List

from ..llm.large_language_model import LargeLanguageModel
from ..requests.query_request import QueryRequest
from .query_executor import QueryExecutor
from pydantic import BaseModel, create_model, Field

class ResultSetWrapper(BaseModel):
    results: List[Dict[str, Any]] = Field(...)


class GaloisQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query_request: QueryRequest) -> Tuple[str, int]:
        return self.llm.send_structured_output_query(query, db_description, ResultSetWrapper)
