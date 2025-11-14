from typing import Tuple, List, Dict, Any
from pydantic import BaseModel, Field
from sqlglot import parse_one, exp

from ..llm.largelanguagemodel import LargeLanguageModel
from ..requests.queryrequest import QueryRequest
from .queryexecutor import QueryExecutor

class ResultSetWrapper(BaseModel):
    results: List[Dict[str, Any]] = Field(default_factory=list)

# Helper functions

def projected_columns(sql: str) -> List[str]:
    s = parse_one(sql)
    return [e.alias_or_name for e in s.expressions]


def key_column(sql: str) -> str:
    return projected_columns(sql)[0]


def key_only_query(sql: str, key: str) -> str:
    s = parse_one(sql)
    s.set("expressions", [exp.column(key)])
    s.set("distinct", True)
    return s.sql()


def tuple_query(sql: str, key: str, value: Any) -> str:
    s = parse_one(sql)
    lit = exp.Literal.string(str(value))
    cond = exp.EQ(this=exp.column(key), expression=lit)
    where = s.args.get("where")
    s.set("where", exp.Where(this=exp.and_(where.this, cond))) if where else s.set("where", exp.Where(this=cond))
    return s.sql()


def cell_query(sql: str, key: str, value: Any, col: str) -> str:
    s = parse_one(sql)
    s.set("expressions", [exp.column(col)])
    lit = exp.Literal.string(str(value))
    cond = exp.EQ(this=exp.column(key), expression=lit)
    where = s.args.get("where")
    s.set("where", exp.Where(this=exp.and_(where.this, cond))) if where else s.set("where", exp.Where(this=cond))
    return s.sql()

# Executors

class TableScanQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm
    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        rows, tokens = self.llm.sendquery(
            query_request.query,
            query_request.dbdescription,
            ResultSetWrapper,
        )
        return rows, tokens

class KeyScanQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm
    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        sql = query_request.query
        key = key_column(sql)
        key_sql = key_only_query(sql, key)
        key_rows, tokens = self.llm.sendquery(
            key_sql,
            query_request.dbdescription,
            ResultSetWrapper,
        )
        all_rows: List[Dict[str, Any]] = []
        for kr in key_rows:
            v = kr[key]
            tup_sql = tuple_query(sql, key, v)
            rows, t = self.llm.sendquery(
                tup_sql,
                query_request.dbdescription,
                ResultSetWrapper,
            )
            tokens += t
            all_rows.extend(rows)
        return all_rows, tokens

class GaloisWoQueryExecutor(QueryExecutor):
    def __init__(self, llm: LargeLanguageModel):
        self.llm = llm
    def execute(self, query_request: QueryRequest) -> Tuple[List[BaseModel], int]:
        sql = query_request.query
        cols = projected_columns(sql)
        key = cols[0]
        key_sql = key_only_query(sql, key)
        key_rows, tokens = self.llm.sendquery(
            key_sql,
            query_request.dbdescription,
            ResultSetWrapper,
        )
        result: List[Dict[str, Any]] = []
        for kr in key_rows:
            v = kr[key]
            row: Dict[str, Any] = {key: v}
            for col in cols[1:]:
                cell_sql = cell_query(sql, key, v, col)
                cell_rows, t = self.llm.sendquery(
                    cell_sql,
                    query_request.dbdescription,
                    ResultSetWrapper,
                )
                tokens += t
                if cell_rows:
                    row[col] = cell_rows[0].get(col)
            result.append(row)
        return result, tokens
