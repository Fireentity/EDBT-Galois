from ..llm.large_language_model_config import LargeLanguageModelConfig
from ...llm.chatgpt_large_language_model import ChatGPTLargeLanguageModel
from typing import Literal

from ...llm.large_language_model import LargeLanguageModel


class ChatGPTLargeLanguageModelConfig(LargeLanguageModelConfig):
    kind: Literal['chatgpt']
    key: str

    def to_runtime(self, temperature: float) -> LargeLanguageModel:
        return ChatGPTLargeLanguageModel(self.key, temperature)