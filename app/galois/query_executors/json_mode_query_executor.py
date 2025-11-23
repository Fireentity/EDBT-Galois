from typing import List, Tuple, Any, Dict

from ..llm.json_mode_llm import JsonModeLLM
from ..requests.query_request import QueryRequest
from ..query_executors.query_executor import QueryExecutor
from pydantic import BaseModel, create_model, Field, ConfigDict


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results")


class JsonModeQueryExecutor(QueryExecutor):
    def __init__(self, user_prompt: str, system_prompt: str, llm: JsonModeLLM):
        self.llm = llm
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description
        }

        return self.llm.send_query(
            self.user_prompt.format(**replacements),
            self.system_prompt.format(**replacements),
            ResponseModel
        )
