from typing import List

from ..llm.large_language_model import LargeLanguageModel
from ..query_executors.query_executor import QueryExecutor


class SimpleQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query: str, db_description: str) -> tuple[str, int]:
        return self.llm.send_query(query,db_description)
