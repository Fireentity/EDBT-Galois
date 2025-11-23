import json
from enum import Enum
from typing import Optional
import logging

from langchain_ibm import WatsonxLLM
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_ibm import ChatWatsonx
from langchain_core.callbacks import BaseCallbackHandler

from ..llm.json_mode_llm import JsonModeLLM

logger = logging.getLogger(__name__)


class WatsonxModel(str, Enum):
    """JSON-serializable enum for Watsonx model selection"""
    GRANITE_3_3_8B_INSTRUCT = "GRANITE_3_3_8B_INSTRUCT"
    GRANITE_4_H_SMALL = "GRANITE_4_H_SMALL"
    MISTRAL_MEDIUM_2505 = "MISTRAL_MEDIUM_2505"
    LLAMA_3_3_70B_INSTRUCT = "LLAMA_3_3_70B_INSTRUCT"
    LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8 = "LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8"


WATSONX_MODEL_FACTORY = {

    WatsonxModel.GRANITE_3_3_8B_INSTRUCT: lambda api_key, url, project_id, temperature, max_tokens, min_tokens,
                                                 repetition_penalty: ChatWatsonx(
        model_id="ibm/granite-3-3-8b-instruct",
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

    def __init__(self) -> None:
        self.total_tokens = 0

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs) -> None:
        usage = {}
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
        self.total_tokens += int(usage.get("total_tokens", 0))


class JsonModeIBMLLM(JsonModeLLM):

    def __init__(
            self,
            api_key: str,
            temperature: float,
            model: WatsonxModel,
            url: str = "https://us-south.ml.cloud.ibm.com",
            project_id: Optional[str] = None,
            max_tokens: Optional[int] = None,
            min_tokens: Optional[int] = 1,
            repetition_penalty: Optional[float] = 1.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.repetition_penalty = repetition_penalty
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
            min_tokens=min_tokens,
            repetition_penalty=repetition_penalty,
        )
