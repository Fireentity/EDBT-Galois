import duckdb

from galois.seeder.db_seeder import DatabaseSeeder


class DuckdbSeeder(DatabaseSeeder):
    """
    Concrete implementation of DatabaseSeeder for DuckDB.

    This class executes a provided SQL script file against a DuckDB
    connection passed externally to the `seed` method.

    Attributes
    ----------
    sql_file : str
        Path to the SQL file containing the seeding script.

    Methods
    -------
    seed(connection)
        Executes the SQL script using the provided DuckDB connection.
    """

    def seed(self, connection: duckdb.DuckDBPyConnection):
        """
        Execute the SQL seeding script on the provided DuckDB connection.

        Parameters
        ----------
        connection : duckdb.DuckDBPyConnection
            An active DuckDB connection object on which the SQL script will be executed.

        Raises
        ------
        FileNotFoundError
            If the SQL file does not exist.
        RuntimeError
            If there is an error executing the SQL script.
        """
        try:
            with open(self.sql_file, 'r') as file:
                sql_script = file.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"SQL file '{self.sql_file}' not found.")

        try:
            connection.execute(sql_script)
        except Exception as e:
            raise RuntimeError(f"Failed to execute SQL script: {e}")
