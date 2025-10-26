from typing import Literal

from .query_executor_config import QueryExecutorConfig
from ...llm.large_language_model import LargeLanguageModel
from ...query_executors.galois_query_executor import GaloisQueryExecutor
from ...query_executors.query_executor import QueryExecutor


class GaloisQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['galois']

    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        return GaloisQueryExecutor(llm)
