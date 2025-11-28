import json
from typing import List, Tuple

from pydantic import BaseModel

from .sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from ..llm.structured_output_llm import StructuredOutputLLM
from ..query_executors.query_executor import QueryExecutor
from ..requests.query_request import QueryRequest


class StructuredOutputQueryExecutor(QueryExecutor, SQLToJSONSchemaMixin):
    def __init__(self, user_prompt: str, system_prompt: str, llm: StructuredOutputLLM):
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
            result_model=self.create_result_model(
                self.extract_schema_from_sql(query_request.query, query_request.creational_queries)
            ),
            validation_result_model=self.create_result_model(
                self.extract_schema_from_sql(query_request.query, query_request.creational_queries)
            )
        )
