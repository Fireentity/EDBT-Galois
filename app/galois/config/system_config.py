from typing import Union, Dict, Annotated

from pydantic import BaseModel
from pydantic import Field

from .llm.chatgpt_large_language_model_config import LargeLanguageModelConfig, ChatGPTLargeLanguageModelConfig
from .query_executor.galois_query_executor_config import GaloisQueryExecutorConfig
from .query_executor.simple_query_executor_config import SimpleQueryExecutorConfig
from .query_executor.structured_output_query_executor_config import StructuredOutputQueryExecutorConfig
from .seeder.duckdb_seeder_config import DuckdbSeederConfig

class SystemConfig(BaseModel):
    llm: Union[ChatGPTLargeLanguageModelConfig] = Field(discriminator='kind')
    database_seeder: Union[DuckdbSeederConfig] = Field(discriminator='kind')
    query_executor: Union[GaloisQueryExecutorConfig, SimpleQueryExecutorConfig, StructuredOutputQueryExecutorConfig] = Field(discriminator='kind')
