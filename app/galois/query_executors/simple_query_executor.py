from typing import List, Tuple, Any, Dict

from ..llm.large_language_model import LargeLanguageModel
from ..requests.query_request import QueryRequest
from ..query_executors.query_executor import QueryExecutor
from pydantic import BaseModel, create_model, Field

class ResultSetWrapper(BaseModel):
    results: List[Dict[str, Any]] = Field(...)


class SimpleQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query: str, db_description: str) -> Tuple[str, int]:
        return self.llm.send_query(query,db_description, ResultSetWrapper)
