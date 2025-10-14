import dataclasses
import os
import re
from typing import Literal

from galois.config.seeder.db_seeder_config import DatabaseSeederConfig
from galois.seeder.duckdb_seeder import DuckdbSeeder


@dataclasses.dataclass
class DuckdbSeederConfig(DatabaseSeederConfig):
    kind: Literal['duckdb']
    file_regex: str

    def to_runtime(self, folder: str) -> DuckdbSeeder:
        pattern = re.compile(self.file_regex)
        files = os.listdir(folder)

        match = next((f for f in files if pattern.fullmatch(f)), None)

        if not match:
            raise FileNotFoundError(
                f"No file found in '{folder}' matching pattern '{self.file_regex}'"
            )

        return DuckdbSeeder(sql_file=os.path.join(folder, match))
