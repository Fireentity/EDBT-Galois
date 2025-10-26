from ..llm.large_language_model import LargeLanguageModel
from .query_executor import QueryExecutor


class GaloisQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query: str) -> str:
        return self.llm.send_query(query)
