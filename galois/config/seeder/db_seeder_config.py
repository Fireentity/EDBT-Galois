from abc import ABC, abstractmethod

from galois.seeder.db_seeder import DatabaseSeeder


class DatabaseSeederConfig(ABC):

    @abstractmethod
    def to_runtime(self, folder: str) -> DatabaseSeeder:
        pass