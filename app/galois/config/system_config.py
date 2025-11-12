from typing import Union

from pydantic import BaseModel
from pydantic import Field

from .llm.chatgpt_large_language_model_config import ChatGPTLargeLanguageModelConfig
from .query_executor.json_mode_query_executor_config import JsonModeQueryExecutorConfig
from .query_executor.structured_output_query_executor_config import StructuredOutputQueryExecutorConfig
from .seeder.duckdb_seeder_config import DuckdbSeederConfig

class SystemConfig(BaseModel):
    query_executor: Union[StructuredOutputQueryExecutorConfig, JsonModeQueryExecutorConfig] = Field(discriminator='kind')
