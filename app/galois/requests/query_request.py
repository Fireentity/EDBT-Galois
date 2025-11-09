from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    experiment: str
    db_description: str
    creational_queries: str
