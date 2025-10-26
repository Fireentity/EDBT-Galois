from abc import ABC, abstractmethod
import duckdb

class DatabaseSeeder(ABC):
    """
    Abstract base class for database seeders.

    This class provides a blueprint for implementing database seeding logic.
    Subclasses must provide a concrete implementation of the `seed()` method,
    which defines how the SQL seeding script is executed against the database.

    Attributes
    ----------
    sql_file : str
        Path to the SQL file containing the seeding script.

    Methods
    -------
    seed()
        Abstract method that executes the seeding logic. Must be implemented by subclasses.
    """

    def __init__(self, sql_file: str):
        """
        Initialize the DatabaseSeeder with the path to an SQL seeder file.

        Parameters
        ----------
        sql_file : str
            The file path to the SQL script used for seeding the database.

        Raises
        ------
        ValueError
            If `sql_file` is an empty string or None.
        """
        if not sql_file:
            raise ValueError("SQL file path must be provided.")
        self.sql_file = sql_file

    @abstractmethod
    def seed(self, connection: duckdb.DuckDBPyConnection):
        """
        Execute the database seeding logic.

        This method must be implemented by subclasses. It should contain
        the logic to read the SQL script from `sql_file` and execute it
        against the target database.

        Raises
        ------
        NotImplementedError
            If the method is not implemented in a subclass.
        """
        pass
