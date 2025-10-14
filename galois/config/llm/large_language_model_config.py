from abc import ABC, abstractmethod

from galois.llm.large_language_model import LargeLanguageModel


class LargeLanguageModelConfig(ABC):
    @abstractmethod
    def to_runtime(self) -> LargeLanguageModel:
        pass
