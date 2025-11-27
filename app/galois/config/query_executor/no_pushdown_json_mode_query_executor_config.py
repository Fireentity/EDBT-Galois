from typing import Literal, Union
from pydantic import Field

from ..llm.ibm_json_mode_llm_config import IBMJsonModeLLMConfig
from ...config.query_executor.query_executor_config import QueryExecutorConfig
from ...query_executors.query_executor import QueryExecutor

from ..llm.json_mode_llm_config import JsonModeLLMConfig
from ..llm.ibm_json_mode_llm_config import IBMJsonModeLLMConfig

from ...query_executors.no_pushdown_structured_output_query_executor import NoPushdownStructuredOutputQueryExecutor



class NoPushdownJsonModeQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['no-pushdown-json-mode']
    system_prompt: str
    user_prompt: str
    llm: Union[JsonModeLLMConfig, IBMJsonModeLLMConfig] = Field(discriminator='kind')

    def to_runtime(self) -> QueryExecutor:
        return NoPushdownStructuredOutputQueryExecutor(self.user_prompt, self.system_prompt, self.llm.to_runtime())
