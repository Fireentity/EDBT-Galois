from string import Template
from typing import Tuple, List, Any, Optional

from pydantic import BaseModel, Field

from galois.llm.json_mode_llm import JsonModeLLM
from galois.requests.query_request import QueryRequest
from galois.operators.operator import Operator


class ResponseModel(Operator, BaseModel):
    results: List[Any] = Field(title="results", default=[])


class JsonModeOperator:

    def __init__(self, llm: JsonModeLLM, system_prompt: str, user_prompt: str):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.llm = llm

    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[BaseModel], int]:

        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description.model_dump_json()
        }

        user_prompt = user_prompt if user_prompt else self.user_prompt

        return self.llm.send_query(
            Template(self.user_prompt if not user_prompt else user_prompt).safe_substitute(replacements),
            Template(self.system_prompt if not system_prompt else system_prompt).safe_substitute(replacements),
            ResponseModel,
            ResponseModel
        )
