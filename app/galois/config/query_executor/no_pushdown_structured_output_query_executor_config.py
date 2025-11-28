from typing import Literal, Union
from pydantic import Field

from ..llm.ibm_structured_output_llm_config import IBMStructuredOutputLLMConfig
from ..llm.structured_output_llm_config import StructuredOutputLLMConfig
from ...config.query_executor.query_executor_config import QueryExecutorConfig
from ...query_executors.query_executor import QueryExecutor

from ...query_executors.no_pushdown_structured_output_query_executor import NoPushdownStructuredOutputQueryExecutor


class NoPushdownStructuredOutputQueryExecutorConfig(QueryExecutorConfig):
    kind: Literal['no-pushdown-structured-output']
    system_prompt: str
    user_prompt: str
    llm: Union[StructuredOutputLLMConfig, IBMStructuredOutputLLMConfig] = Field(discriminator='kind')

    def to_runtime(self) -> QueryExecutor:
        return NoPushdownStructuredOutputQueryExecutor(self.user_prompt, self.system_prompt, self.llm.to_runtime())
