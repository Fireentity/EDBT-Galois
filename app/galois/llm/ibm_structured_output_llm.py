import json
from enum import Enum
from typing import Optional, Type, Tuple, List
import logging

from pydantic import BaseModel
from langchain_ibm import ChatWatsonx
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

from app.galois.llm.structured_output_llm import StructuredOutputLLM

logger = logging.getLogger(__name__)


class WatsonxModel(str, Enum):
    """JSON-serializable enum for Watsonx model selection with structured output support"""
    # IBM Granite 3.x models (support function calling)
    GRANITE_3_8B_INSTRUCT = "GRANITE_3_8B_INSTRUCT"

    # Meta Llama 3.1+ models (support function calling)
    LLAMA_3_2_1B_INSTRUCT = "LLAMA_3_2_1B_INSTRUCT"
    LLAMA_3_2_3B_INSTRUCT = "LLAMA_3_2_3B_INSTRUCT"
    LLAMA_3_1_8B_INSTRUCT = "LLAMA_3_1_8B_INSTRUCT"
    LLAMA_3_1_70B_INSTRUCT = "LLAMA_3_1_70B_INSTRUCT"
    LLAMA_3_3_70B_INSTRUCT = "LLAMA_3_3_70B_INSTRUCT"
    LLAMA_3_1_405B_INSTRUCT = "LLAMA_3_1_405B_INSTRUCT"

    # Mistral (supports function calling)
    MISTRAL_LARGE = "MISTRAL_LARGE"


# Factory for creating Watsonx model instances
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
    ),

    # Meta Llama 3.1+ models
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
    ),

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
    ),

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
    ),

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
    ),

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

    # Mistral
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


class WatsonxStructuredLLM(StructuredOutputLLM):
    """Watsonx LLM wrapper for structured output operations."""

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
        self._base_client = WATSONX_MODEL_FACTORY[model](
            api_key=api_key,
            url=url,
            project_id=project_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )
