from typing import Literal

from galois.config.query_executor.query_executor_config import QueryExecutorConfig
from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.galois_query_executor import GaloisQueryExecutor
from galois.query_executors.query_executor import QueryExecutor


class GaloisQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['galois']

    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        return GaloisQueryExecutor(llm)
