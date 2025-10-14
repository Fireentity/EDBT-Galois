import dataclasses
from typing import Union, Dict

from onnxruntime.transformers.models.stable_diffusion.diffusion_models import BaseModel
from pydantic import Field

from galois.config.llm.chatgpt_large_language_model_config import ChatGPTLargeLanguageModelConfig
from galois.config.query_executor.galois_query_executor_config import GaloisQueryExecutorConfig
from galois.config.query_executor.simple_query_executor_config import SimpleQueryExecutorConfig
from galois.config.seeder.db_seeder_config import DatabaseSeederConfig
from galois.config.seeder.duckdb_seeder_config import DuckdbSeederConfig
from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.query_executor import QueryExecutor
from galois.readers.query_reader import QueryReader
from galois.seeder.db_seeder import DatabaseSeeder


@dataclasses.dataclass
class SystemConfig(BaseModel):
    llm: Dict[str, Union[ChatGPTLargeLanguageModelConfig]] = Field(..., discriminator='kind')
    database_seeder: Union[DuckdbSeederConfig] = Field(discriminator='kind')
    query_executor: Union[GaloisQueryExecutorConfig, SimpleQueryExecutorConfig] = Field(discriminator='kind')
