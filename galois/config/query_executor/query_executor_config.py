from abc import abstractmethod, ABC

from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.query_executor import QueryExecutor


class QueryExecutorConfig(ABC):
    @abstractmethod
    def to_runtime(self, llm: LargeLanguageModel) -> QueryExecutor:
        pass
