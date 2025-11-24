from abc import ABC
from typing import Literal, Union

from pydantic import BaseModel, Field

from ..llm.structured_output_llm_config import StructuredOutputLLMConfig
from ..llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from ...query_executors.dice_structured_output_query_executor import DICEStructuredOutputQueryExecutor


class DICEStructuredOutputQueryExecutorConfig(BaseModel, ABC):
    kind: Literal['dice-structured-output']
    knowledge_exploration_user_prompt: str
    knowledge_exploration_system_prompt: str
    user_prompt: str
    system_prompt: str
    llm: Union[StructuredOutputLLMConfig, IBMStructuredOutputLLMConfig] = Field(discriminator='kind')

    def to_runtime(self) -> DICEStructuredOutputQueryExecutor:
        return DICEStructuredOutputQueryExecutor(
            knowledge_exploration_user_prompt=self.knowledge_exploration_user_prompt,
            knowledge_exploration_system_prompt=self.knowledge_exploration_system_prompt,
            user_prompt=self.user_prompt,
            system_prompt=self.system_prompt,
            llm=self.llm.to_runtime()
        )
