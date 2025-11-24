import json
from typing import List, Tuple, Any

from pydantic import BaseModel, Field

from .sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from ..llm.structured_output_llm import StructuredOutputLLM
from ..query_executors.query_executor import QueryExecutor
from ..requests.query_request import QueryRequest



class DICEStructuredOutputQueryExecutor(QueryExecutor, SQLToJSONSchemaMixin):
    def __init__(self,
                 knowledge_exploration_user_prompt: str,
                 knowledge_exploration_system_prompt: str,
                 user_prompt: str,
                 system_prompt: str,
                 llm: StructuredOutputLLM):
        self.llm = llm
        self.knowledge_exploration_user_prompt = knowledge_exploration_user_prompt
        self.knowledge_exploration_system_prompt = knowledge_exploration_system_prompt
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        facts = self.llm.send_raw_query(
            self.knowledge_exploration_user_prompt.format(**{
                'QUERY': query_request.query,
            }),
            self.knowledge_exploration_system_prompt.format(**{
                'QUERY': query_request.query,
            })
        )

        result_model = self.create_result_model(
            self.extract_schema_from_sql(query_request.query, query_request.creational_queries)
        )

        replacements = {
            'QUERY': query_request.query,
            'FACTS': facts,
            'DB_DESCRIPTION': query_request.db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        return self.llm.send_query(
            self.user_prompt.format(**replacements),
            self.system_prompt.format(**replacements),
            result_model
        )
