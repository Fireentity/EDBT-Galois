import dataclasses
from typing import Union, Dict, Annotated

from pydantic import BaseModel
from pydantic import Field

from .llm.chatgpt_large_language_model_config import ChatGPTLargeLanguageModelConfig
from .query_executor.galois_query_executor_config import GaloisQueryExecutorConfig
from .query_executor.simple_query_executor_config import SimpleQueryExecutorConfig
from .seeder.duckdb_seeder_config import DuckdbSeederConfig

LLMConfig = Annotated[
    Union[ChatGPTLargeLanguageModelConfig],
    Field(discriminator='kind')
]

@dataclasses.dataclass
class SystemConfig(BaseModel):
    llm: Dict[str, LLMConfig]
    database_seeder: Union[DuckdbSeederConfig] = Field(discriminator='kind')
    query_executor: Union[GaloisQueryExecutorConfig, SimpleQueryExecutorConfig] = Field(discriminator='kind')
