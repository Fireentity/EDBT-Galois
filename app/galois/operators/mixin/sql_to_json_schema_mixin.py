import logging
import re
from typing import Dict, Type, List, Final, Optional

import duckdb
from pydantic import BaseModel, Field, create_model


class SQLToJSONSchemaMixin:
    ARRAY_TYPE_PATTERN: Final[re.Pattern] = re.compile(r'(\w+)\[(\d*)]')

    PRECISION_SEPARATOR_PATTERN: Final[re.Pattern] = re.compile(r'[(\[]')

    DUCKDB_TO_PYTHON_TYPE_MAP: Final[Dict[str, Type]] = {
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

    @staticmethod
    def _process_describe_result(result: list) -> Dict[str, type]:
        schema_dict = {}

        for row in result:
            column_name = row[0]
            column_type = row[1]

            # Clean the column name by removing table prefixes, keeping original case
            cleaned_column_name = column_name.split('.')[-1] if '.' in column_name else column_name

            normalized_type = column_type.strip().upper()
            base_type = SQLToJSONSchemaMixin.PRECISION_SEPARATOR_PATTERN.split(normalized_type)[0].strip()

            if normalized_type in SQLToJSONSchemaMixin.DUCKDB_TO_PYTHON_TYPE_MAP:
                python_type = SQLToJSONSchemaMixin.DUCKDB_TO_PYTHON_TYPE_MAP[normalized_type]
            elif base_type in SQLToJSONSchemaMixin.DUCKDB_TO_PYTHON_TYPE_MAP:
                python_type = SQLToJSONSchemaMixin.DUCKDB_TO_PYTHON_TYPE_MAP[base_type]
            else:
                python_type = str

            schema_dict[cleaned_column_name] = python_type

        return schema_dict

    def create_tables(self, connection, creational_queries: str):
        for stmt in (s.strip() for s in creational_queries.split(';') if s.strip()):
            if stmt.upper().startswith('CREATE'):
                connection.execute(stmt)

    def extract_schema_from_sql(self, conn, query: str, creational_queries: str) -> Dict[str, type]:
        conn.execute("CREATE SCHEMA IF NOT EXISTS target")
        conn.execute("SET schema='target'")
        #self.create_tables(conn, creational_queries)
        result = conn.execute(f"DESCRIBE {query}").fetchall()
        logging.info(f"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA{result}")
        return SQLToJSONSchemaMixin._process_describe_result(result)

    def create_result_model(self, schema_dict: Dict[str, type]) -> Type[BaseModel]:
        # Create field definitions with explicit titles matching field names exactly
        field_definitions = {
            field_name: (
                field_type,
                Field(title=field_name)  # Set title to exact field name
            )
            for field_name, field_type in schema_dict.items()
        }

        single_result_model = create_model('DynamicResultSet', **field_definitions)

        return create_model(
            'ResultSetWrapper',
            results=(List[single_result_model], ...)
        )

    def create_shallow_result_model(self, schema_dict: Dict[str, type]) -> Type[BaseModel]:
        # Create field definitions with explicit titles matching field names exactly
        field_definitions = {
            field_name: (
                Optional[field_type],
                Field(default=None,title=field_name)  # Set title to exact field name
            )
            for field_name, field_type in schema_dict.items()
        }

        single_result_model = create_model('DynamicResultSet', **field_definitions)

        return create_model(
            'ResultSetWrapper',
            results=(List[single_result_model], ...)
        )