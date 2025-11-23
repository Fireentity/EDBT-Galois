from abc import ABC
from typing import Literal, Union

from pydantic import BaseModel, Field

from ..llm.ibm_json_mode_llm_config import IBMJsonModeLLMConfig
from ..llm.json_mode_llm_config import JsonModeLLMConfig
from ...query_executors.dice_json_mode_query_executor import DICEJsonModeQueryExecutor


class DICEJsonModeQueryExecutorConfig(BaseModel, ABC):
    kind: Literal['dice-json-mode']
    knowledge_exploration_user_prompt: str
    knowledge_exploration_system_prompt: str
    user_prompt: str
    system_prompt: str
    llm: Union[JsonModeLLMConfig, IBMJsonModeLLMConfig] = Field(discriminator='kind')

    def to_runtime(self) -> DICEJsonModeQueryExecutor:
        return DICEJsonModeQueryExecutor(
            knowledge_exploration_user_prompt=self.knowledge_exploration_user_prompt,
            knowledge_exploration_system_prompt=self.knowledge_exploration_system_prompt,
            user_prompt=self.user_prompt,
            system_prompt=self.system_prompt,
            llm=self.llm.to_runtime()
        )
