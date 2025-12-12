from string import Template
from typing import Tuple, List, Any, Optional

from pydantic import BaseModel, Field
import json

from galois.llm.structured_output_llm import StructuredOutputLLM
from galois.requests.query_request import QueryRequest
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results",default=[])

class StructuredOutputOperator(SQLToJSONSchemaMixin):

    def __init__(self, llm: StructuredOutputLLM, system_prompt: str = None, user_prompt: str = None):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.llm = llm

    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[BaseModel], int]:
        result_model = self.create_result_model(
            self.extract_schema_from_sql(connection, query_request.query)
        )
        replacements = {
            'JSONFORMAT': json.dumps(result_model.model_json_schema()),
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description.model_dump_json()
        }

        llm_response_data, tokens =  self.llm.send_query(
            Template(self.user_prompt if not user_prompt else user_prompt).safe_substitute(replacements),
            Template(self.system_prompt if not system_prompt else system_prompt).safe_substitute(replacements),
            result_model=self.create_result_model(
                self.extract_schema_from_sql(connection, query_request.query)
            ),
            validation_result_model=self.create_shallow_result_model(
                self.extract_schema_from_sql(connection, query_request.query)
            )
        )

        return getattr(llm_response_data, 'results', []), tokens
