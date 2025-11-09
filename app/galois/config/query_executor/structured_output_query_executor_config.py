from typing import Literal

from galois.config.query_executor.query_executor_config import QueryExecutorConfig
from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.query_executor import QueryExecutor
from galois.query_executors.structured_output_query_executor import StructuredOutputQueryExecutor


class StructuredOutputQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['structured-output']

    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        return StructuredOutputQueryExecutor(llm)

