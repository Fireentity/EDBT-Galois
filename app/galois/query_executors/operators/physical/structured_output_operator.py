from typing import Tuple, List, Any, Optional

from pydantic import BaseModel, Field

from app.galois.llm.structured_output_llm import StructuredOutputLLM
from app.galois.query_executors.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from app.galois.requests.query_request import QueryRequest


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results",default=[])

class StructuredOutputOperator(SQLToJSONSchemaMixin):

    def __init__(self, llm: StructuredOutputLLM, system_prompt: str, user_prompt: str):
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
            result_model=self.create_result_model(
                self.extract_schema_from_sql(query_request.query, query_request.creational_queries)
            ),
            validation_result_model=self.create_shallow_result_model(
                self.extract_schema_from_sql(query_request.query, query_request.creational_queries)
            )
        )
