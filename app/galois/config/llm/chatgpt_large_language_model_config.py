from ..llm.large_language_model_config import LargeLanguageModelConfig
from ...llm.chatgpt_large_language_model import ChatGPTLargeLanguageModel
from typing import Literal

from ...llm.large_language_model import LargeLanguageModel


class ChatGPTLargeLanguageModelConfig(LargeLanguageModelConfig):
    kind: Literal['chatgpt']
    key: str
    system_prompt: str
    user_prompt: str
    temperature: float
    model: str

    def to_runtime(self) -> LargeLanguageModel:
        return ChatGPTLargeLanguageModel(self.key, self.temperature,self.system_prompt,self.user_prompt, self.model)