from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn

from galois.config.system_config import SystemConfig


class QueryRequest(BaseModel):
    provider: Optional[str] = "openai"
    tau: Optional[float] = 0.6
    max_iter: Optional[int] = 10
    schem_path: str
    sql: str


class QueryResponse(BaseModel):
    rows: list[str]
    tokens: int
    error: str


class GaloisServer:

    def __init__(self, config: SystemConfig):
        self.app = FastAPI()
        self.config = config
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
        self.config.database_seeder.to_runtime(request.schem_path)
        llm = self.config.llm[request.provider].to_runtime()
        response = self.config.query_executor.to_runtime(llm).execute(request.sql)
        return QueryResponse(tokens=0, rows=[response], error="")
