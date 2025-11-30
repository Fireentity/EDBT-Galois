from typing import Tuple, List, Any, Optional, Union

from pydantic import BaseModel, Field

from app.galois.query_executors.operators.physical.json_mode_operator import JsonModeOperator
from app.galois.query_executors.operators.physical.structured_output_operator import StructuredOutputOperator
from app.galois.query_executors.sql_to_json_schema_mixin import SQLToJSONSchemaMixin
from app.galois.requests.query_request import QueryRequest


class ResponseModel(BaseModel):
    results: List[Any] = Field(title="results", default=[])


class DiceOperator(SQLToJSONSchemaMixin):

    def __init__(self,
                 knowledge_exploration_user_prompt: str,
                 knowledge_exploration_system_prompt: str,
                 user_prompt: str,
                 system_prompt: str,
                 knowledge_exploration_operator: Union[JsonModeOperator, StructuredOutputOperator],
                 child_operator: Union[JsonModeOperator, StructuredOutputOperator]):
        self.knowledge_exploration_user_prompt = knowledge_exploration_user_prompt
        self.knowledge_exploration_system_prompt = knowledge_exploration_system_prompt
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt
        self.knowledge_exploration_operator = knowledge_exploration_operator
        self.child_operator = child_operator

    def execute(self, query_request: QueryRequest, user_prompt: Optional[str], system_prompt: Optional[str]) -> Tuple[
        List[BaseModel], int]:
        facts = self.knowledge_exploration_operator.execute(
            query_request,
            self.knowledge_exploration_user_prompt.format(**{
                'QUERY': query_request.nl_query,
            }),
            self.knowledge_exploration_system_prompt.format(**{
                'QUERY': query_request.nl_query,
            })
        )

        replacements = {
            'FACTS': facts,
        }

        return self.child_operator.execute(
            query_request,
            self.user_prompt.format(**replacements) if not user_prompt else user_prompt,
            self.system_prompt.format(**replacements) if not system_prompt else system_prompt
        )
