from typing import Tuple, List, Optional

from pydantic import BaseModel

from galois.requests.query_request import QueryRequest


class Operator:
    def execute(self,
                connection,
                query_request: QueryRequest,
                user_prompt: Optional[str] = None,
                system_prompt: Optional[str] = None
                ) -> Tuple[List[BaseModel], int]:
        pass
