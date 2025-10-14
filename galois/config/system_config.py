import dataclasses

from galois.llm.large_language_model import LargeLanguageModel
from galois.query_executors.query_executor import QueryExecutor
from galois.readers.query_reader import QueryReader
from galois.seeder.db_seeder import DatabaseSeeder


@dataclasses.dataclass
class SystemConfig:
    database_seeder: DatabaseSeeder
    llm: LargeLanguageModel
    query_executor: QueryExecutor
