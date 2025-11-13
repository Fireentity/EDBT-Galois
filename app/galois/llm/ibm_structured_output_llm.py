import json
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel
from langchain_ibm import ChatWatsonx
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

from ..llm.structured_output_llm import StructuredOutputLLM

logger = logging.getLogger(__name__)


class WatsonxModel(str, Enum):
    """JSON-serializable enum for Watsonx model selection with structured output support"""
    # IBM Granite 3.x models (support function calling)
    GRANITE_3_8B_INSTRUCT = "GRANITE_3_8B_INSTRUCT"
    GRANITE_3_3_8B_INSTRUCT = "GRANITE_3_3_8B_INSTRUCT"

    # Meta Llama 3.1+ models (support function calling)
    LLAMA_3_2_1B_INSTRUCT = "LLAMA_3_2_1B_INSTRUCT"
    LLAMA_3_2_3B_INSTRUCT = "LLAMA_3_2_3B_INSTRUCT"
    LLAMA_3_1_8B_INSTRUCT = "LLAMA_3_1_8B_INSTRUCT"
    LLAMA_3_1_70B_INSTRUCT = "LLAMA_3_1_70B_INSTRUCT"
    LLAMA_3_3_70B_INSTRUCT = "LLAMA_3_3_70B_INSTRUCT"
    LLAMA_3_1_405B_INSTRUCT = "LLAMA_3_1_405B_INSTRUCT"

    LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8 = "LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8"

    # Mistral (supports function calling)
    MISTRAL_LARGE = "MISTRAL_LARGE"


# Factory for creating Watsonx model instances
WATSONX_MODEL_FACTORY = {

    #model exists
    WatsonxModel.GRANITE_3_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="ibm/granite-3-8b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),

    WatsonxModel.GRANITE_3_3_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="ibm/granite-3-3-8b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),

    # does not exist
    # Meta Llama 3.1+ models
    # WatsonxModel.LLAMA_3_2_1B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
    #     model_id="meta-llama/llama-3-2-1b-instruct",
    #     url=url,
    #     apikey=api_key,
    #     project_id=project_id,
    #     params={
    #         "temperature": temperature,
    #         "max_new_tokens": max_tokens,
    #         "decoding_method": "greedy" if temperature == 0 else "sample",
    #     },
    # ),

    # does not exist
    # WatsonxModel.LLAMA_3_2_3B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
    #     model_id="meta-llama/llama-3-2-3b-instruct",
    #     url=url,
    #     apikey=api_key,
    #     project_id=project_id,
    #     params={
    #         "temperature": temperature,
    #         "max_new_tokens": max_tokens,
    #         "decoding_method": "greedy" if temperature == 0 else "sample",
    #     },
    # ),

    # does  not exist
    # WatsonxModel.LLAMA_3_1_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
    #     model_id="meta-llama/llama-3-1-8b-instruct",
    #     url=url,
    #     apikey=api_key,
    #     project_id=project_id,
    #     params={
    #         "temperature": temperature,
    #         "max_new_tokens": max_tokens,
    #         "decoding_method": "greedy" if temperature == 0 else "sample",
    #     },
    # ),

    #model does not exist
    # WatsonxModel.LLAMA_3_1_70B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
    #     model_id="meta-llama/llama-3-1-70b-instruct",
    #     url=url,
    #     apikey=api_key,
    #     project_id=project_id,
    #     params={
    #         "temperature": temperature,
    #         "max_new_tokens": max_tokens,
    #         "decoding_method": "greedy" if temperature == 0 else "sample",
    #     },
    # ),

    # model exists
    WatsonxModel.LLAMA_3_3_70B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-3-70b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),


    # model exists
    WatsonxModel.LLAMA_3_1_405B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-1-405b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),

    WatsonxModel.LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ),


    #model does not exist
    # Mistral
    # WatsonxModel.MISTRAL_LARGE: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
    #     model_id="mistralai/mistral-large",
    #     url=url,
    #     apikey=api_key,
    #     project_id=project_id,
    #     params={
    #         "temperature": temperature,
    #         "max_new_tokens": max_tokens,
    #         "decoding_method": "greedy" if temperature == 0 else "sample",
    #     },
    # ),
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
        """
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.url = url
        self.project_id = project_id

        # Base client without structured output binding
        self._client = WATSONX_MODEL_FACTORY[model](
            api_key=api_key,
            url=url,
            project_id=project_id,
            temperature=temperature,
            max_tokens=max_tokens,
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
            result_model.model_json_schema(),
            method="json_schema",
            strict=True,
            include_raw=True
        )

        # Capture token usage via callbacks
        usage_cb = _UsageCallback()
        response = structured_llm.invoke(lc_messages, config={"callbacks": [usage_cb]})
        parsed_result = response["parsed"]

        token_count = usage_cb.total_tokens
        result_count = len(getattr(parsed_result, 'results', []))
        logger.info("LLM Response:\n%s", response["raw"])
        logger.info("Query completed: %d result(s) returned, %d token(s) used", result_count, token_count)

        return getattr(parsed_result, 'results', []), token_count
