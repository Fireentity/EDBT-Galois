from pydantic import BaseModel, RootModel

from pydantic import BaseModel
from typing import List, Dict


class Column(BaseModel):
    name: str
    dtype: str


class Table(BaseModel):
    keys: List[str]
    columns: Dict[str, str]

class DBDescriptionWrapper(RootModel):
    root: Dict[str, Table]

class QueryRequest(BaseModel):
    query: str
    experiment: str
    db_description: DBDescriptionWrapper
    creational_queries: str

    def get_sqlglot_schema(self) -> Dict[str, Dict[str, str]]:
        return {
            table_name: table_desc.columns
            for table_name, table_desc in self.db_description.root.items()
        }

    def get_table_keys(self) -> Dict[str, List[str]]:
        return {name: table.keys for (name, table) in self.db_description.root.items()}

