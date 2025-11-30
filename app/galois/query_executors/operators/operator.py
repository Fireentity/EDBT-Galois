from typing import Tuple, List

from pydantic import BaseModel

from app.galois.requests.query_request import QueryRequest


class Operator:
    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        pass