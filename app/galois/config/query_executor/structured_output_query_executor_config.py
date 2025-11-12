from typing import Literal

from ...config.query_executor.query_executor_config import QueryExecutorConfig
from ...query_executors.query_executor import QueryExecutor

from ..llm.structured_output_llm_config import StructuredOutputLLMConfig
from ...query_executors.structured_output_query_executor import StructuredOutputQueryExecutor


class StructuredOutputQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['structured-output']
    llm: StructuredOutputLLMConfig

    def to_runtime(self) -> QueryExecutor:
        return StructuredOutputQueryExecutor(self.llm.to_runtime())

