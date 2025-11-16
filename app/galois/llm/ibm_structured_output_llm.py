import json
import pprint
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel, TypeAdapter
from json_repair import repair_json
from langchain_ibm import ChatWatsonx
from langchain_ibm import WatsonxLLM
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

from ..llm.structured_output_llm import StructuredOutputLLM

logger = logging.getLogger(__name__)


class WatsonxModel(str, Enum):
    """JSON-serializable enum for Watsonx model selection with structured output support"""

    GRANITE_3_3_8B_INSTRUCT = "GRANITE_3_3_8B_INSTRUCT"
    GRANITE_4_H_SMALL = "GRANITE_4_H_SMALL"
    MISTRAL_MEDIUM_2505 = "MISTRAL_MEDIUM_2505"
    LLAMA_3_3_70B_INSTRUCT = "LLAMA_3_3_70B_INSTRUCT"
    LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8 = "LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8"


WATSONX_MODEL_FACTORY = {
    WatsonxModel.GRANITE_3_3_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens, min_tokens,
                                                 repetition_penalty: ChatWatsonx(
        model_id="ibm/granite-3-8b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),
    WatsonxModel.GRANITE_4_H_SMALL: lambda api_key, url, project_id, temperature, max_tokens, min_tokens,
                                           repetition_penalty: ChatWatsonx(
        model_id="ibm/granite-4-h-small",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),
    WatsonxModel.MISTRAL_MEDIUM_2505: lambda api_key, url, project_id, temperature, max_tokens, min_tokens,
                                             repetition_penalty: ChatWatsonx(
        model_id="mistralai/mistral-medium-2505",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),
    WatsonxModel.LLAMA_3_3_70B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens, min_tokens,
                                                repetition_penalty: ChatWatsonx(
        model_id="meta-llama/llama-3-3-70b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),
    WatsonxModel.LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8: lambda api_key, url, project_id, temperature, max_tokens,
                                                                min_tokens, repetition_penalty: ChatWatsonx(
        model_id="meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "decoding_method": "greedy" if temperature == 0 else "sample",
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


class StructuredOutputIBMLLM(StructuredOutputLLM):
    """Watsonx LLM wrapper for structured output operations."""

    def __init__(
            self,
            api_key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: WatsonxModel,
            project_id: str,
            max_tokens: int,
            min_tokens: Optional[int] = 1,
            repetition_penalty: Optional[float] = 1.0,
            url: str = "https://us-south.ml.cloud.ibm.com",
    ):
        """
        Initialize the Watsonx LLM wrapper with structured output support.

        Args:
            api_key: IBM Cloud API key
            temperature: Temperature for generation
            system_prompt: System prompt template
            user_prompt: User prompt template
            model: WatsonxModel enum value
            url: Watsonx API URL (default: US South)
            project_id: Watsonx project ID
            max_tokens: Maximum tokens to generate
            min_tokens: Minimum tokens to generate (default: 1)
            repetition_penalty: Repetition penalty (default: 1.0)
        """
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.repetition_penalty = repetition_penalty
        self.temperature = temperature
        self.url = url
        self.project_id = project_id

        self._client = WATSONX_MODEL_FACTORY[model](
            api_key=api_key,
            url=url,
            project_id=project_id,
            temperature=temperature,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            repetition_penalty=repetition_penalty,
        )

    def send_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[
        List[BaseModel], int]:
        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        lc_messages = [
            SystemMessage(content=self.system_prompt.format(**replacements)),
            HumanMessage(content=self.user_prompt.format(**replacements)),
        ]

        structured_llm = self._client.with_structured_output(
            result_model.model_json_schema(),
            method="json_schema",
            strict=True,
        )

        usage_cb = _UsageCallback()
        llm_response = structured_llm.invoke(lc_messages, config={"callbacks": [usage_cb]})
        response_text = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
        logger.info("\n:LLM: %s\nQuery: %s\nStructured output schema: %s\nResponse:\n%s",
                    self.model.value,
                    query,
                    json.dumps(result_model.model_json_schema(), indent=2),
                    response_text)
        adapter = TypeAdapter(result_model)
        response_data = adapter.validate_json(repair_json(response_text))
        return getattr(result_model.model_validate(response_data), 'results', []), usage_cb.total_tokens
