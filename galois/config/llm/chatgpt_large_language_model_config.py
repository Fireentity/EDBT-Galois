from galois.config.llm.large_language_model_config import LargeLanguageModelConfig
from galois.llm.chatgpt_large_language_model import ChatGPTLargeLanguageModel


class ChatGPTLargeLanguageModelConfig(LargeLanguageModelConfig):
    def to_runtime(self):
        return ChatGPTLargeLanguageModel()