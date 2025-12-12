import os
import duckdb
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
import logging
import json

from galois.parser.sql_parser import remove_aliases, qualify_sql_columns, register_fuzzy_functions
from galois.requests.query_request import QueryRequest
from galois.config.profile_system_config import ProfileSystemConfig
from galois.operators.mixin.sql_to_json_schema_mixin import SQLToJSONSchemaMixin


logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("ibm_watsonx_ai").setLevel(logging.WARNING)
logging.getLogger("ibm_watson_machine_learning").setLevel(logging.WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

DEFAULT_HOST = os.getenv("HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("PORT", "8000"))


class QueryResponse(BaseModel):
    rows: List[Dict[str, Any]]
    tokens: int
    error: str


class HealthCheck(BaseModel):
    status: str = "ok"


class GaloisServer(SQLToJSONSchemaMixin):

    def __init__(self, config: ProfileSystemConfig):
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

        self.pipelines = {
            name: p.operator.to_runtime()
            for name, p in config.profiles.items()
        }

    def start(self, host: str | None = None, port: int | None = None):
        host = host or DEFAULT_HOST
        port = port or DEFAULT_PORT
        logger.info(f"Starting GALOIS server on http://{host}:{port}")
        uvicorn.run(self.app, host=host, port=port, access_log=False)

    async def health_check(self) -> HealthCheck:
        return HealthCheck(status="ok")

    async def run_queries(self, request: QueryRequest) -> QueryResponse:
        try:
            logging.info("=" * 100)
            logging.info(f"Original query: {request.query}")

            connection = duckdb.connect(":memory:")
            connection.execute("CREATE SCHEMA IF NOT EXISTS target")
            connection.execute("SET schema=target")

            self.create_tables(connection, request.creational_queries)
            register_fuzzy_functions(connection)

            request = request.model_copy(
                update={"query": qualify_sql_columns(request.query, request.get_sqlglot_schema())}
            )
            request = request.model_copy(
                update={"query": remove_aliases(request.query)}
            )

            logging.info(f"Cleaned query: {request.query}")

            rows, tokens = self.pipelines[request.experiment].execute(connection, request)

            logger.info(f"Query completed: {len(rows)} rows, {tokens} tokens")

            dict_rows = [
                r.dict() if hasattr(r, "dict")
                else dict(r) if hasattr(r, "__dict__")
                else r
                for r in rows
            ]

            return QueryResponse(tokens=tokens, rows=dict_rows, error="")

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            return QueryResponse(tokens=0, rows=[], error=f"Invalid JSON response: {str(e)}")

        except Exception as e:
            logger.error("Query execution failed", exc_info=True)
            return QueryResponse(tokens=0, rows=[], error=str(e))
