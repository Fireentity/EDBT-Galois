from typing import Literal

from ...config.query_executor.query_executor_config import QueryExecutorConfig
from ...query_executors.query_executor import QueryExecutor
from ...query_executors.json_mode_query_executor import JsonModeQueryExecutor

from ..llm.json_mode_llm_config import JsonModeLLMConfig


class JsonModeQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['json-mode']
    llm: JsonModeLLMConfig

    def to_runtime(self) -> QueryExecutor:
        return JsonModeQueryExecutor(self.llm.to_runtime())