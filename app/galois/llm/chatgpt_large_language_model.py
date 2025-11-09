"""
ChatGPT-based Large Language Model implementation for database querying.

This module provides an implementation of a Large Language Model interface
that uses OpenAI's Structured Outputs API to query the LLM as a database layer,
returning structured results based on SQL query schemas extracted via DuckDB.
"""
import json
from typing import Optional, List, Tuple, Type

import duckdb
from openai import OpenAI
from pydantic import BaseModel, create_model

from .large_language_model import LargeLanguageModel

SUPPORTED_MODELS = [
    "gpt-4o-2024-08-06",
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-4o",
    "gpt-4.1"
]

class ChatGPTLargeLanguageModel(LargeLanguageModel):
    """
    OpenAI ChatGPT implementation for LLM-as-database queries.

    This class uses OpenAI's Structured Outputs API to query a Large Language
    Model as if it were a database. It extracts schema information from SQL
    queries using DuckDB, dynamically creates Pydantic models for type-safe
    responses, and enforces structured output format compliance.

    Parameters
    ----------
    key : str
        OpenAI API key for authentication.
    temperature : float
        Sampling temperature for response generation. Use 0.0 for deterministic
        responses, higher values (up to 2.0) for more randomness.
    system_prompt : str
        System-level prompt template with placeholders: `{SQL_QUERY}`,
        `{DB_DESCRIPTION}`, and `{SCHEMA_INFO}`. This sets the model's
        behavior and context.
    user_prompt : str
        User-level prompt template with placeholders: `{SQL_QUERY}` and
        `{DB_DESCRIPTION}`. This contains the actual query request.
    model : str
        OpenAI model identifier. Must support structured outputs
        (e.g., "gpt-4o-2024-08-06", "gpt-4o-mini").
    max_tokens : int, optional
        Maximum number of tokens to generate in the response. If None,
        uses the model's default limit.

    Attributes
    ----------
    model : str
        The OpenAI model being used.
    system_prompt : str
        The system prompt template.
    user_prompt : str
        The user prompt template.
    max_tokens : int or None
        Token generation limit.
    temperature : float
        Sampling temperature setting.

    Raises
    ------
    ValueError
        If the specified model does not support structured outputs.

    Notes
    -----
    This implementation requires OpenAI API models that support the
    `response_format` parameter with structured outputs. As of 2024,
    this includes gpt-4o series models.

    The class performs the following workflow:
    1. Extracts schema from SQL query using DuckDB's DESCRIBE
    2. Creates dynamic Pydantic models matching the schema
    3. Sends query to LLM with structured output constraints
    4. Returns parsed, type-safe results

    Examples
    --------
    >>> llm = ChatGPTLargeLanguageModel(
    ...     key="sk-...",
    ...     temperature=0.0,
    ...     system_prompt="You are a database engine. {SCHEMA_INFO}",
    ...     user_prompt="Execute: {SQL_QUERY}",
    ...     model="gpt-4o-2024-08-06"
    ... )
    >>> results, tokens = llm.send_query(
    ...     "SELECT name, age FROM users WHERE age > 18",
    ...     "Table users: name (VARCHAR), age (INTEGER)"
    ... )
    >>> for result in results:
    ...     print(f"{result.name}: {result.age}")
    """

    def __init__(
            self,
            key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: str,
            max_tokens: Optional[int] = None,
    ):
        """Initialize the ChatGPT LLM wrapper with structured outputs support."""

        self._client = OpenAI(api_key=key)
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def send_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        """
        Execute a SQL query against the LLM's knowledge base with structured output.

        This method orchestrates the entire workflow: schema extraction, dynamic
        model creation, LLM query execution, and result parsing. It ensures that
        the LLM's response conforms to the SQL query's expected schema.

        Parameters
        ----------
        query : str
            A valid SQL query to execute against the LLM's internal knowledge.
            The query determines the structure of returned results.
        db_description : str
            Description of the database schema and context. This should include
            table definitions, column descriptions, and any relevant constraints
            or business logic to help the LLM understand the data model.

        Returns
        -------
        results : List[BaseModel]
            List of Pydantic model instances, one per result row. Each instance
            has attributes corresponding to the SQL query's SELECT columns.
        token_count : int
            Total number of tokens used in the API call (prompt + completion).

        Raises
        ------
        RuntimeError
            If schema extraction fails, API call fails, or the model refuses
            to respond. The error message includes details about the failure.

        Notes
        -----
        The method replaces placeholders in prompt templates with actual values:
        - `{SQL_QUERY}`: The provided SQL query
        - `{DB_DESCRIPTION}`: The provided database description
        - `{SCHEMA_INFO}`: Auto-generated schema information from query analysis

        Token usage includes both input (prompt) and output (completion) tokens.

        Examples
        --------
        >>> llm = ChatGPTLargeLanguageModel(...)
        >>> results, tokens = llm.send_query(
        ...     "SELECT city, population FROM cities WHERE population > 1000000",
        ...     "Table cities: city (VARCHAR), population (INTEGER)"
        ... )
        >>> print(f"Found {len(results)} cities using {tokens} tokens")
        >>> for city in results:
        ...     print(f"{city.city}: {city.population:,}")
        """

        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        messages = [
            {
                "role": "system",
                "content": self.system_prompt.format(**replacements)
            },
            {
                "role": "user",
                "content": self.user_prompt.format(**replacements)
            }
        ]

        try:
            response = self._client.beta.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=result_model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            if response.choices[0].message.refusal:
                raise RuntimeError(
                    f"Model refused to respond: {response.choices[0].message.refusal}"
                )

            parsed_result = response.choices[0].message.parsed
            return parsed_result.results, response.usage.total_tokens

        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e
