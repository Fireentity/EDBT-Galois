from abc import abstractmethod, ABC

from ...llm.large_language_model import LargeLanguageModel
from ...query_executors.query_executor import QueryExecutor
from pydantic import BaseModel


class QueryExecutorConfig(ABC, BaseModel):
    @abstractmethod
    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        pass
