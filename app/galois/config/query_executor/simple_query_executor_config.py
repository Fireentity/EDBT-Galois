from typing import Literal

from galois.config.query_executor.query_executor_config import QueryExecutorConfig
from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.simple_query_executor import SimpleQueryExecutor
from galois.query_executors.query_executor import QueryExecutor


class SimpleQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['simple']

    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        return SimpleQueryExecutor(llm)