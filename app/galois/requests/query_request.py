from pydantic import BaseModel


from pydantic import BaseModel
from typing import List, Dict


class Column(BaseModel):
    name: str
    dtype: str


class Table(BaseModel):
    name: str
    keys: List[str]
    columns: List[Column]


class DatabaseDescription(BaseModel):
    tables: List[Table]

    def get_table_keys(self) -> Dict[str, List[str]]:
        """
        Build a dictionary mapping table names to their primary keys.

        Returns:
            Dict[str, List[str]]: A dictionary where keys are table names
                                  and values are lists of primary key column names.
        """
        return {table.name: table.keys for table in self.tables}


class QueryRequest(BaseModel):
    query: str
    experiment: str
    db_description: DatabaseDescription
    creational_queries: str
