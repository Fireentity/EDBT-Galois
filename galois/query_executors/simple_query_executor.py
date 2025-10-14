from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.query_executor import QueryExecutor


class SimpleQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm

    def execute(self, query: str) -> str:
        return self.llm.send_query(query)
