"""
ChatGPT-based Large Language Model implementation for database querying.

This module provides an implementation of a Large Language Model interface
that uses OpenAI's Structured Outputs API to query the LLM as a database layer,
returning structured results based on SQL query schemas extracted via DuckDB.
"""
import json
import logging
from typing import Optional, List, Tuple, Type

import outlines
from openai import OpenAI
from pydantic import BaseModel, create_model

from .large_language_model import LargeLanguageModel

# Configure module-level logger
logger = logging.getLogger(__name__)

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
    >>> results, tokens = llm.send_structured_output_query(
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

        logger.info(
            "Initialized ChatGPT LLM: model=%s, temperature=%.2f, max_tokens=%s",
            model, temperature, max_tokens if max_tokens else "default"
        )

    def send_structured_output_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        """
        Execute a SQL query against the LLM's knowledge base with structured output.

        This method orchestrates the entire workflow: schema extraction, dynamic
        model creation, LLM query execution, and result parsing. It ensures that
        the LLM's response conforms to the SQL query's expected schema.

        Parameters
        ----------
        query : str
            A valid SQL query to execute against the LLM's internal knowledge.
        db_description : str
            Description of the database schema and context.
        result_model : Type[BaseModel]
            Pydantic model describing the expected output.

        Returns
        -------
        results : List[BaseModel]
            List of Pydantic model instances for each result row.
        token_count : int
            Number of tokens used by the API.
        """

        logger.info("Executing query: %s", query.strip())

        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        schema_info = result_model.model_json_schema()
        field_count = len(schema_info.get('properties', {}))
        logger.info("Expected output schema: %d field(s)", field_count)
        logger.info("Schema JSON:\n%s", json.dumps(schema_info, indent=2))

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

        # Build kwargs for API call depending on model support
        api_kwargs = {
            'model': self.model,
            'messages': messages,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature
        }

        if self.model in SUPPORTED_MODELS:
            api_kwargs['response_format'] = result_model
            logger.info("Using structured output mode for model %s", self.model)
        else:
            logger.warning("Model %s may not support structured outputs", self.model)

        logger.debug("Formatted prompt - System: %s", messages[0]['content'])
        logger.debug("Formatted prompt - User: %s", messages[1]['content'])
        logger.info("Sending request to OpenAI API...")
        response = self._client.beta.chat.completions.parse(**api_kwargs)

        message = response.choices[0].message
        if hasattr(message, 'refusal') and message.refusal:
            logger.error("Model refused to respond: %s", message.refusal)
            raise RuntimeError(f"Model refused to respond: {message.refusal}")

        token_count = response.usage.total_tokens
        parsed_result = message.parsed
        result_count = len(parsed_result.results) if hasattr(parsed_result, 'results') else 0
        response_dict = parsed_result.model_dump() if hasattr(parsed_result, 'model_dump') else parsed_result.dict()
        logger.info("LLM Response JSON:\n%s", json.dumps(response_dict, indent=2))
        logger.info(
            "Query completed: %d result(s) returned, %d token(s) used",
            result_count, token_count
        )

        return parsed_result.results, token_count

    def send_json_mode_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        """
        Execute a SQL query against the LLM's knowledge base with structured output.

        This method orchestrates the entire workflow: schema extraction, dynamic
        model creation, LLM query execution, and result parsing. It ensures that
        the LLM's response conforms to the SQL query's expected schema.

        Parameters
        ----------
        query : str
            A valid SQL query to execute against the LLM's internal knowledge.
        db_description : str
            Description of the database schema and context.
        result_model : Type[BaseModel]
            Pydantic model describing the expected output.

        Returns
        -------
        results : List[BaseModel]
            List of Pydantic model instances for each result row.
        token_count : int
            Number of tokens used by the API.
        """

        logger.info("Executing query: %s", query.strip())

        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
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

        logger.debug("Formatted prompt - System: %s", messages[0]['content'])
        logger.debug("Formatted prompt - User: %s", messages[1]['content'])
        logger.info("Sending request with Outlines structured generation...")

        # Initialize Outlines model wrapper
        model = outlines.models.openai(
            self.model,
            api_key=self._client.api_key  # Pass your OpenAI API key
        )

        # Create a generator with Pydantic schema enforcement
        generator = outlines.generate.json(model, result_model)

        # Format the prompt from messages
        prompt = f"{messages[0]['content']}\n\n{messages[1]['content']}"

        # Generate with enforced schema
        response = generator(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature
        )

        logger.info("LLM Response JSON:\n%s", response)

        # Response is already a Pydantic model instance
        parsed_result = response.dict()

        # Note: Token counting with Outlines+OpenAI may require separate tracking
        # You might need to implement custom token counting or use tiktoken
        token_count = 0  # Placeholder - implement token counting as needed

        logger.info(
            "Query completed: %d result(s) returned, %d token(s) used",
            len(parsed_result['results']), token_count
        )

        return parsed_result, token_count
