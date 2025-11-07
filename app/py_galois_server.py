from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
import logging
import json

from galois.config.profile_system_config import ProfileSystemConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str
    experiment: str
    db_description: str



class QueryResponse(BaseModel):
    rows: List[Dict[str, Any]]
    tokens: int
    error: str


class HealthCheck(BaseModel):
    status: str = "ok"


class GaloisServer:

    def __init__(self, config: ProfileSystemConfig):
        self.app = FastAPI()
        self.config = config
        self.pipelines = {}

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

        self.pipelines = {name: p.query_executor.to_runtime(p.llm.to_runtime()) for name, p in config.profiles.items()}

    def start(self, host: str = "0.0.0.0", port: int = 8000):
        logger.info("Starting GALOIS server on http://0.0.0.0:8000")
        uvicorn.run(self.app, host=host, port=port)

    async def health_check(self) -> HealthCheck:
        """
        GET /health endpoint for Docker health checks.
        """
        return HealthCheck(status="ok")

    async def run_queries(self, request: QueryRequest) -> QueryResponse:
        """
        POST /query endpoint that receives a QueryRequest object and processes the query files.
        """

        try:
            rows, tokens  = (self.pipelines[request.experiment].execute(request.query, request.db_description))
            logger.info(f"Query completed: {len(rows)} rows, {tokens} tokens")

            try:
                parsed_response = json.loads(rows)["results"]
            except json.JSONDecodeError as e:
                parsed_response = []
                print(f"Error while JSON parsing: {e}")
                return QueryResponse(tokens=tokens, rows=parsed_response, error="")
            return QueryResponse(tokens=tokens, rows=parsed_response, error="")

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            return QueryResponse(tokens=0, rows=[], error=f"Invalid JSON response: {str(e)}")
        except Exception as e:
            logger.error(f"Query execution failed: {e}", exc_info=True)
            return QueryResponse(tokens=0, rows=[], error=str(e))
