import json
from enum import Enum
from typing import Optional
import logging

from langchain_ibm import ChatWatsonx
from langchain_core.callbacks import BaseCallbackHandler

from ..llm.json_mode_llm import JsonModeLLM

logger = logging.getLogger(__name__)


class WatsonxModel(str, Enum):
    """JSON-serializable enum for Watsonx model selection"""
    # IBM Granite models (cost-effective)
    GRANITE_3_8B_INSTRUCT = "GRANITE_3_8B_INSTRUCT"
    GRANITE_13B_CHAT_V2 = "GRANITE_13B_CHAT_V2"
    GRANITE_13B_INSTRUCT_V2 = "GRANITE_13B_INSTRUCT_V2"
    GRANITE_20B_MULTILINGUAL = "GRANITE_20B_MULTILINGUAL"

    # Meta Llama models
    LLAMA_3_2_1B_INSTRUCT = "LLAMA_3_2_1B_INSTRUCT"
    LLAMA_3_2_3B_INSTRUCT = "LLAMA_3_2_3B_INSTRUCT"
    LLAMA_3_1_8B_INSTRUCT = "LLAMA_3_1_8B_INSTRUCT"
    LLAMA_3_8B_INSTRUCT = "LLAMA_3_8B_INSTRUCT"
    LLAMA_3_1_70B_INSTRUCT = "LLAMA_3_1_70B_INSTRUCT"
    LLAMA_3_70B_INSTRUCT = "LLAMA_3_70B_INSTRUCT"
    LLAMA_3_3_70B_INSTRUCT = "LLAMA_3_3_70B_INSTRUCT"
    LLAMA_3_405B_INSTRUCT = "LLAMA_3_405B_INSTRUCT"

    # Other models
    FLAN_T5_XL_3B = "FLAN_T5_XL_3B"
    FLAN_UL2_20B = "FLAN_UL2_20B"
    MISTRAL_LARGE = "MISTRAL_LARGE"


# Factory for creating Watsonx model instances with JSON mode
WATSONX_MODEL_FACTORY = {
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
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.GRANITE_13B_CHAT_V2: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="ibm/granite-13b-chat-v2",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.GRANITE_13B_INSTRUCT_V2: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="ibm/granite-13b-instruct-v2",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.GRANITE_20B_MULTILINGUAL: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="ibm/granite-20b-multilingual",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    # Meta Llama models
    WatsonxModel.LLAMA_3_2_1B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-2-1b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_2_3B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-2-3b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_1_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-1-8b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-8b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_1_70B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-1-70b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_70B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-70b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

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
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.LLAMA_3_405B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="meta-llama/llama-3-405b-instruct",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    # Other models
    WatsonxModel.FLAN_T5_XL_3B: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="google/flan-t5-xl-3b",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.FLAN_UL2_20B: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="google/flan-ul2-20b",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),

    WatsonxModel.MISTRAL_LARGE: lambda api_key, url, project_id, temperature, max_tokens: ChatWatsonx(
        model_id="mistralai/mistral-large",
        url=url,
        apikey=api_key,
        project_id=project_id,
        params={
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "decoding_method": "greedy" if temperature == 0 else "sample",
        },
    ).bind(response_format={"type": "json_object"}),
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


class JsonModeIBMLLM(JsonModeLLM):
    """Watsonx LLM wrapper for JSON mode operations."""

    def __init__(
            self,
            api_key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: WatsonxModel,
            url: str = "https://us-south.ml.cloud.ibm.com",
            project_id: Optional[str] = None,
            max_tokens: Optional[int] = None,
    ):
        """
        Initialize the Watsonx LLM wrapper with JSON mode enforced.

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

        # Client is already bound with JSON mode
        self._client = WATSONX_MODEL_FACTORY[model](
            api_key=api_key,
            url=url,
            project_id=project_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )
