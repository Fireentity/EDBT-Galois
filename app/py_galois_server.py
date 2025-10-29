from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import logging
import os
import glob
import json

from galois.config.system_config import SystemConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    provider: Optional[str] = "openai"
    tau: float
    max_iter: Optional[int] = 10
    schema_path: str
    sql: str


class QueryResponse(BaseModel):
    rows: List[Dict[str, Any]]
    tokens: int
    error: str


class HealthCheck(BaseModel):
    status: str = "ok"


class GaloisServer:

    def __init__(self, config: SystemConfig):
        self.app = FastAPI()
        self.config = config
        logger.info("Initializing GALOIS server")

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
        logger.info("Starting GALOIS server on http://0.0.0.0:8000")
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
        logger.info(f"Received query request: provider={request.provider}, tau={request.tau}")

        # Extract dataset info
        current_dataset_folder = os.path.dirname(request.schema_path)
        current_dataset_folder_name = os.path.basename(current_dataset_folder)
        logger.debug(f"Dataset folder: {current_dataset_folder_name}")

        # Seed database
        try:
            self.config.database_seeder.to_runtime(current_dataset_folder)
        except Exception as e:
            logger.error(f"Database seeding failed: {e}")
            return QueryResponse(tokens=0, rows=[], error=f"Database seeding error: {str(e)}")

        # Initialize LLM
        try:
            llm = self.config.llm[request.provider].to_runtime(request.tau)
            logger.debug(f"LLM initialized: {request.provider}")
        except Exception as e:
            logger.error(f"LLM initialization failed: {e}")
            return QueryResponse(tokens=0, rows=[], error=f"LLM initialization error: {str(e)}")

        # Find schema file
        schema_pattern = os.path.join(current_dataset_folder, f"*{current_dataset_folder_name}.json")
        database_schema = next(iter(glob.glob(schema_pattern)), None)

        if database_schema is None:
            logger.error(f"Schema file not found: {schema_pattern}")
            return QueryResponse(tokens=0, rows=[], error="Schema file not found")

        logger.debug(f"Using schema: {os.path.basename(database_schema)}")

        # Execute query
        try:
            response_str = self.config.query_executor.to_runtime(llm).execute(request.sql, database_schema)
            logger.info(f"Query executed successfully (response length: {len(response_str)} chars)")

            # Parse JSON response
            response_dict = json.loads(response_str)
            rows = response_dict.get("results", [])
            tokens = len(response_str)

            logger.info(f"Query completed: {len(rows)} rows, {tokens} tokens")
            return QueryResponse(tokens=tokens, rows=rows, error="")

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            return QueryResponse(tokens=0, rows=[], error=f"Invalid JSON response: {str(e)}")
        except Exception as e:
            logger.error(f"Query execution failed: {e}", exc_info=True)
            return QueryResponse(tokens=0, rows=[], error=str(e))
