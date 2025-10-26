from ..llm.large_language_model_config import LargeLanguageModelConfig
from ...llm.chatgpt_large_language_model import ChatGPTLargeLanguageModel
from typing import Literal


class ChatGPTLargeLanguageModelConfig(LargeLanguageModelConfig):
    kind: Literal['chatgpt']

    def to_runtime(self):
        return ChatGPTLargeLanguageModel()