import json
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)

class StructuredOutputModel(str, Enum):
    """JSON-serializable enum for structured output model selection"""
    GPT_4O = "GPT_4O"
    GPT_4O_2024_11_20 = "GPT_4O_2024_11_20"
    GPT_4O_2024_08_06 = "GPT_4O_2024_08_06"
    GPT_4O_MINI = "GPT_4O_MINI"
    GPT_4O_MINI_2024_07_18 = "GPT_4O_MINI_2024_07_18"
    O3_MINI = "O3_MINI"
    O3_MINI_2025_01_31 = "O3_MINI_2025_01_31"


# Factory for creating model instances
STRUCTURED_MODEL_FACTORY = {
    StructuredOutputModel.GPT_4O: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.GPT_4O_2024_11_20: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-11-20",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.GPT_4O_2024_08_06: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-08-06",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.GPT_4O_MINI: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.GPT_4O_MINI_2024_07_18: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini-2024-07-18",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.O3_MINI: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="o3-mini",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
    StructuredOutputModel.O3_MINI_2025_01_31: lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="o3-mini-2025-01-31",
        temperature=temperature,
        max_tokens=max_tokens,
    ),
}


class _UsageCallback(BaseCallbackHandler):
    """Capture total token usage from the underlying LLM run."""
    def __init__(self) -> None:
        self.total_tokens = 0

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs) -> None:
        usage = {}
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
        self.total_tokens += int(usage.get("total_tokens", 0))


class StructuredOutputLLM:

    def __init__(
            self,
            api_key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: StructuredOutputModel,
            max_tokens: Optional[int] = None,
    ):
        """Initialize the ChatGPT LLM wrapper with structured outputs support."""
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._client = STRUCTURED_MODEL_FACTORY[model](key=api_key, temperature=temperature, max_tokens=max_tokens)

        logger.info(
            "Initialized ChatGPT LLM: model=%s, temperature=%.2f, max_tokens=%s",
            model, temperature, max_tokens if max_tokens else "default"
        )

    def send_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        logger.info("Executing query: %s", query.strip())

        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        schema_info = result_model.model_json_schema()
        logger.info("Schema JSON:\n%s", json.dumps(schema_info, indent=2))

        lc_messages = [
            SystemMessage(content=self.system_prompt.format(**replacements)),
            HumanMessage(content=self.user_prompt.format(**replacements)),
        ]

        # Bind structured output to the model using Pydantic schema
        structured_llm = self._client.with_structured_output(
            result_model,
            method="json_schema",
            strict=True,
        )

        # Capture token usage via callbacks
        usage_cb = _UsageCallback()
        parsed_result = structured_llm.invoke(lc_messages, config={"callbacks": [usage_cb]})

        token_count = usage_cb.total_tokens
        result_count = len(getattr(parsed_result, 'results', []))
        response_dict = parsed_result.model_dump() if hasattr(parsed_result, 'model_dump') else parsed_result.dict()

        logger.info("LLM Response:\n%s", json.dumps(response_dict, indent=2))
        logger.info("Query completed: %d result(s) returned, %d token(s) used", result_count, token_count)

        return getattr(parsed_result, 'results', []), token_count
