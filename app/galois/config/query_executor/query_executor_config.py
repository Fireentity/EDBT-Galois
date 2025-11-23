from abc import abstractmethod, ABC

from pydantic import BaseModel

from ...query_executors.query_executor import QueryExecutor


class QueryExecutorConfig(ABC, BaseModel):
    @abstractmethod
    def to_runtime(self) -> QueryExecutor:
        pass
