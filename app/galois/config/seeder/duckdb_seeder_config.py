import dataclasses
import os
import re
from typing import Literal

from .db_seeder_config import DatabaseSeederConfig
from ...seeder.duckdb_seeder import DuckdbSeeder


@dataclasses.dataclass
class DuckdbSeederConfig(DatabaseSeederConfig):
    kind: Literal['duckdb']
    file_regex: str

    def to_runtime(self, schema_file: str) -> DuckdbSeeder:
        pattern = re.compile(self.file_regex)
        files = os.listdir(os.path.dirname(schema_file))

        match = next((f for f in files if pattern.fullmatch(f)), None)

        if not match:
            raise FileNotFoundError(
                f"No file found in '{schema_file}' matching pattern '{self.file_regex}'"
            )

        return DuckdbSeeder(sql_file=os.path.join(schema_file, match))
