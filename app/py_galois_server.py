from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import logging

from galois.config.system_config import SystemConfig

logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    provider: Optional[str] = "openai"
    tau: float
    max_iter: Optional[int] = 10
    schema_path: str
    sql: str


class QueryResponse(BaseModel):
    rows: List[str]
    tokens: int
    error: str


class HealthCheck(BaseModel):
    status: str = "ok"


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
        self.app.add_api_route(
            "/health",
            self.health_check,
            methods=["GET"],
            response_model=HealthCheck,
            status_code=200,
            tags=["healthcheck"],
        )

    def start(self):
        uvicorn.run(self.app, host="0.0.0.0", port=8000)

    async def health_check(self) -> HealthCheck:
        """
        GET endpoint for Docker health checks.
        """
        return HealthCheck(status="ok")

    async def run_queries(self, request: QueryRequest) -> QueryResponse:
        """
        POST endpoint che riceve un oggetto QueryRequest e processa i file delle query.
        """
        self.config.database_seeder.to_runtime(request.schema_path)
        llm = self.config.llm[request.provider].to_runtime()
        response = self.config.query_executor.to_runtime(llm).execute(request.sql)
        logger.info(f"Query executed successfully. Response length: {len(response)}")
        return QueryResponse(tokens=len(response), rows=response, error="")
