import json
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel, ValidationError

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)

class JsonModeModel(Enum):
    # GPT-4o family
    GPT_4O = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4O_2024_11_20 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-11-20",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4O_2024_08_06 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-08-06",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4O_2024_05_13 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-2024-05-13",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4O_MINI = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4O_MINI_2024_07_18 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4o-mini-2024-07-18",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    # GPT-4 Turbo family
    GPT_4_TURBO = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4_TURBO_2024_04_09 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo-2024-04-09",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4_TURBO_PREVIEW = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4-turbo-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4_0125_PREVIEW = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4-0125-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_4_1106_PREVIEW = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-4-1106-preview",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    # GPT-3.5 Turbo family (models after 1106)
    GPT_35_TURBO = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_35_TURBO_0125 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo-0125",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    GPT_35_TURBO_1106 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="gpt-3.5-turbo-1106",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    # Reasoning models (o-series)
    O3_MINI = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="o3-mini",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    O3_MINI_2025_01_31 = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="o3-mini-2025-01-31",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    O4_MINI = lambda key, temperature, max_tokens: ChatOpenAI(
        api_key=key,
        model="o4-mini",
        temperature=temperature,
        max_tokens=max_tokens,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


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
    ):
        """Initialize the ChatGPT LLM wrapper to use JSON mode."""
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

        # Instantiate model with JSON mode enabled via model_kwargs above
        self._client = model.value(key=api_key, temperature=temperature, max_tokens=max_tokens)

        logger.info(
            "Initialized ChatGPT LLM (JSON mode): model=%s, temperature=%.2f, max_tokens=%s",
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

        usage_cb = _UsageCallback()
        llm_response = self._client.invoke(lc_messages, config={"callbacks": [usage_cb]})

        response_text = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
        response_data = json.loads(response_text)

        logger.info("LLM Response:\n%s", json.dumps(response_data, indent=2))

        results_list = response_data.get('results', [])

        validated_results = [result_model.model_validate(item) for item in results_list]

        token_count = usage_cb.total_tokens
        logger.info("Query completed: %d result(s) returned, %d token(s) used",
                    len(validated_results), token_count)

        return validated_results, token_count
