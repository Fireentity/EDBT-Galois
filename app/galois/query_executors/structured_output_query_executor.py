import re
from typing import List, Tuple, Dict, Type, Optional

from ..llm.structured_output_llm import StructuredOutputLLM
from ..query_executors.query_executor import QueryExecutor
from ..requests.query_request import QueryRequest
from pydantic import BaseModel, create_model, Field
import duckdb

# Compiled regex patterns for performance optimization
ARRAY_TYPE_PATTERN = re.compile(r'(\w+)\[(\d*)]')
PRECISION_SEPARATOR_PATTERN = re.compile(r'[(\[]')

# Comprehensive type mapping from DuckDB to Python/Pydantic types
DUCKDB_TO_PYTHON_TYPE_MAP = {
    # String types
    'VARCHAR': str,
    'TEXT': str,
    'CHAR': str,
    'BPCHAR': str,
    'STRING': str,
    # Integer types
    'INTEGER': int,
    'BIGINT': int,
    'SMALLINT': int,
    'TINYINT': int,
    'HUGEINT': int,
    'UTINYINT': int,
    'USMALLINT': int,
    'UINTEGER': int,
    'UBIGINT': int,
    # Floating-point types
    'DOUBLE': float,
    'FLOAT': float,
    'REAL': float,
    'DECIMAL': float,
    'NUMERIC': float,
    # Boolean types
    'BOOLEAN': bool,
    'BOOL': bool,
    # Date and time types
    'DATE': str,
    'TIMESTAMP': str,
    'TIMESTAMPTZ': str,
    'TIME': str,
    'TIMETZ': str,
    'INTERVAL': str,
    # Other types
    'UUID': str,
    'BLOB': bytes,
    'BYTEA': bytes,
    'JSON': str,
}


def _process_describe_result(result: list) -> Dict[str, type]:
    schema_dict = {}

    for row in result:
        column_name = row[0]
        column_type = row[1]

        # Clean the column name by removing table prefixes, keeping original case
        cleaned_column_name = column_name.split('.')[-1] if '.' in column_name else column_name

        normalized_type = column_type.strip().upper()
        base_type = PRECISION_SEPARATOR_PATTERN.split(normalized_type)[0].strip()

        if normalized_type in DUCKDB_TO_PYTHON_TYPE_MAP:
            python_type = DUCKDB_TO_PYTHON_TYPE_MAP[normalized_type]
        elif base_type in DUCKDB_TO_PYTHON_TYPE_MAP:
            python_type = DUCKDB_TO_PYTHON_TYPE_MAP[base_type]
        else:
            python_type = str

        schema_dict[cleaned_column_name] = python_type

    return schema_dict


def _extract_schema_from_sql(query: str, creational_queries: str) -> Dict[str, type]:
    with duckdb.connect(':memory:') as conn:
        for stmt in (s.strip() for s in creational_queries.split(';') if s.strip()):
            if stmt.upper().startswith('CREATE'):
                conn.execute(stmt)
        result = conn.execute(f"DESCRIBE {query}").fetchall()
        return _process_describe_result(result)


def _create_result_models(schema_dict: Dict[str, type]) -> Type[BaseModel]:
    # Create field definitions with explicit titles matching field names exactly
    field_definitions = {
        field_name: (
            field_type,
            Field(default=None, title=field_name)  # Set title to exact field name
        )
        for field_name, field_type in schema_dict.items()
    }

    single_result_model = create_model('DynamicResultSet', **field_definitions)

    return create_model(
        'ResultSetWrapper',
        results=(List[single_result_model], ...)
    )


class StructuredOutputQueryExecutor(QueryExecutor):
    def __init__(self, user_prompt: str, system_prompt: str, llm: StructuredOutputLLM):
        self.llm = llm
        self.user_prompt = user_prompt
        self.system_prompt = system_prompt

    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        result_model = _create_result_models(
            _extract_schema_from_sql(query_request.query, query_request.creational_queries))

        replacements = {
            'QUERY': query_request.query,
            'DB_DESCRIPTION': query_request.db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        return self.llm.send_query(
            self.user_prompt.format(**replacements),
            self.system_prompt.format(**replacements),
            result_model
        )
