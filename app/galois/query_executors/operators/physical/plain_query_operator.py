from typing import Optional

from app.galois.llm.json_mode_llm import JsonModeLLM
from app.galois.query_executors.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from app.galois.requests.query_request import QueryRequest


class PlainOperator(SQLToJSONSchemaMixin):

    def __init__(self, llm: JsonModeLLM, system_prompt: str, user_prompt: str):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.llm = llm

    def execute(self, query_request: QueryRequest, user_prompt: Optional[str], system_prompt: Optional[str]) -> str:
        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description
        }

        return self.llm.send_raw_query(
            self.user_prompt.format(**replacements) if not user_prompt else user_prompt,
            self.system_prompt.format(**replacements) if not system_prompt else system_prompt
        )
