from typing import Tuple, List, Any, Optional

from pydantic import BaseModel, Field

from app.galois.llm.json_mode_llm import JsonModeLLM
from app.galois.requests.query_request import QueryRequest


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class JsonModeOperator:

    def __init__(self, llm: JsonModeLLM, system_prompt: str, user_prompt: str):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.llm = llm

    def execute(self, query_request: QueryRequest, user_prompt: Optional[str], system_prompt: Optional[str]) -> Tuple[List[BaseModel], int]:

        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description
        }

        return self.llm.send_query(
            self.user_prompt.format(**replacements) if not user_prompt else user_prompt,
            self.system_prompt.format(**replacements) if not system_prompt else system_prompt,
            ResponseModel,
            ResponseModel
        )
