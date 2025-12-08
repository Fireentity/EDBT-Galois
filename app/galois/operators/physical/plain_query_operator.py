from typing import Optional, Tuple, List

from pydantic import BaseModel

from galois.llm.json_mode_llm import JsonModeLLM
from galois.requests.query_request import QueryRequest
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin


class PlainOperator(SQLToJSONSchemaMixin):

    def __init__(self, llm: JsonModeLLM, system_prompt: str, user_prompt: str):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.llm = llm

    def execute(self,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> str:
        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description.model_dump_json()
        }

        return self.llm.send_raw_query(
            self.user_prompt.format(**replacements) if not user_prompt else user_prompt.format(**replacements),
            self.system_prompt.format(**replacements) if not system_prompt else system_prompt.format(**replacements)
        )
