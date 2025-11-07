from abc import ABC, abstractmethod
from typing import List, Tuple


class QueryExecutor(ABC):
    """
    Abstract base class defining the interface for query executor implementations.

    A query executor is responsible for receiving a natural language query,
    processing it (e.g., by sending it to an LLM or other backend),
    and returning the resulting output.
    """

    @abstractmethod
    def execute(self, query: str, db_description: str) -> Tuple[str, int]:
        """
        Execute a natural language query and return the result.

        Parameters
        ----------
        query : str
            The natural language query to be executed.

        Returns
        -------
        str
            The response or result generated from executing the query.
            :param query:
            :param db_description:
        """
        pass
