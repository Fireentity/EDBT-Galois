from abc import ABC, abstractmethod

from ...llm.large_language_model import LargeLanguageModel
from pydantic import BaseModel


class LargeLanguageModelConfig(BaseModel, ABC):
    @abstractmethod
    def to_runtime(self, temperature: float) -> LargeLanguageModel:
        pass
