from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn

from galois.config.system_config import SystemConfig


class QueryRequest(BaseModel):
    provider: Optional[str] = "openai"
    tau: Optional[float] = 0.6
    max_iter: Optional[int] = 10
    sql: str


class QueryResponse:
    pass


class GaloisServer:
    def __init__(self, config: SystemConfig):
        self.config = config
        self.app = FastAPI()
        self.app.add_api_route(
            "/query",
            self.run_queries,
            methods=["POST"],
            response_model=QueryResponse,
            status_code=201,
            tags=["queries"],
        )

    def start(self):
        uvicorn.run(self.app, host="127.0.0.1", port=8000)

    async def run_queries(self, request: QueryRequest) -> QueryResponse:
        """
        POST endpoint che riceve un oggetto QueryRequest e processa i file delle query.
        """

        pass
