import json
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel, ValidationError, TypeAdapter
from json_repair import repair_json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)


class JsonModeModel(str, Enum):
    """JSON-serializable enum for model selection"""
    GPT_4O = "GPT_4O"
    GPT_4O_2024_11_20 = "GPT_4O_2024_11_20"
    GPT_4O_2024_08_06 = "GPT_4O_2024_08_06"
    GPT_4O_2024_05_13 = "GPT_4O_2024_05_13"
    GPT_4O_MINI = "GPT_4O_MINI"
    GPT_4O_MINI_2024_07_18 = "GPT_4O_MINI_2024_07_18"
    GPT_4_TURBO = "GPT_4_TURBO"
    GPT_4_TURBO_2024_04_09 = "GPT_4_TURBO_2024_04_09"
    GPT_4_TURBO_PREVIEW = "GPT_4_TURBO_PREVIEW"
    GPT_4_0125_PREVIEW = "GPT_4_0125_PREVIEW"
    GPT_4_1106_PREVIEW = "GPT_4_1106_PREVIEW"
    GPT_35_TURBO = "GPT_35_TURBO"
    GPT_35_TURBO_0125 = "GPT_35_TURBO_0125"
    GPT_35_TURBO_1106 = "GPT_35_TURBO_1106"
    O3_MINI = "O3_MINI"
    O3_MINI_2025_01_31 = "O3_MINI_2025_01_31"
    O4_MINI = "O4_MINI"


# Factory for creating model instances
MODEL_FACTORY = {
    JsonModeModel.GPT_4O: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4O_2024_11_20: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-11-20",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4O_2024_08_06: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-08-06",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4O_2024_05_13: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-05-13",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4O_MINI: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4O_MINI_2024_07_18: lambda key, temperature, max_tokens, min_tokens,
                                                 frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini-2024-07-18",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4_TURBO: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4_TURBO_2024_04_09: lambda key, temperature, max_tokens, min_tokens,
                                                 frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo-2024-04-09",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4_TURBO_PREVIEW: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4_0125_PREVIEW: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4-0125-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_4_1106_PREVIEW: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-4-1106-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_35_TURBO: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_35_TURBO_0125: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo-0125",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.GPT_35_TURBO_1106: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo-1106",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    # Reasoning models - no temperature parameter
    JsonModeModel.O3_MINI: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="o3-mini",
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.O3_MINI_2025_01_31: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="o3-mini-2025-01-31",
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
    ),
    JsonModeModel.O4_MINI: lambda key, temperature, max_tokens, min_tokens, frequency_penalty: ChatOpenAI(
        api_key=key,
        model="o4-mini",
        max_tokens=max_tokens,
        model_kwargs={
            "response_format": {"type": "json_object"},
            "min_tokens": min_tokens,
            "frequency_penalty": frequency_penalty,
        },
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


class JsonModeLLM:
    def __init__(
            self,
            api_key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: JsonModeModel,
            max_tokens: Optional[int] = None,
            min_tokens: Optional[int] = None,
            frequency_penalty: Optional[float] = None,
    ):
        """Initialize the ChatGPT LLM wrapper to use JSON mode."""
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.frequency_penalty = frequency_penalty
        self.temperature = temperature
        self._client = MODEL_FACTORY[model](
            key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            frequency_penalty=frequency_penalty,
        )

    def send_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description
        }

        lc_messages = [
            SystemMessage(content=self.system_prompt.format(**replacements)),
            HumanMessage(content=self.user_prompt.format(**replacements)),
        ]

        usage_cb = _UsageCallback()
        llm_response = self._client.invoke(lc_messages, config={"callbacks": [usage_cb]})
        response_text = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
        logger.info("\n:LLM: %s\nQuery: %s\nStructured output schema: %s\nResponse:\n%s",
                    self.model.value,
                    query,
                    json.dumps(result_model.model_json_schema(), indent=2),
                    response_text)
        adapter = TypeAdapter(result_model)
        response_data = adapter.validate_json(repair_json(response_text))
        return getattr(result_model.model_validate(response_data), 'results', []), usage_cb.total_tokens
