from typing import Literal, Union
from pydantic import Field

from ...config.query_executor.query_executor_config import QueryExecutorConfig
from ...query_executors.query_executor import QueryExecutor
from ...query_executors.json_mode_query_executor import JsonModeQueryExecutor

from ..llm.json_mode_llm_config import JsonModeLLMConfig
from ..llm.ibm_json_mode_llm_config import IBMJsonModeLLMConfig


class JsonModeQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['json-mode']
    system_prompt: str
    user_prompt: str
    llm: Union[JsonModeLLMConfig, IBMJsonModeLLMConfig] = Field(discriminator='kind')

    def to_runtime(self) -> QueryExecutor:
        return JsonModeQueryExecutor(self.system_prompt, self.user_prompt, self.llm.to_runtime())
