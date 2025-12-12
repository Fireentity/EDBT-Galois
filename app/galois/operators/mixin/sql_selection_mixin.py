from typing import Set

import sqlglot
import sqlglot.expressions as exp
from sqlglot.optimizer.qualify import qualify


class SQLSelectionMixin:
    @staticmethod
    def add_columns_to_select(parsed: exp.Expression, new_columns: Set[str]) -> None:
        if not new_columns:
            return
        parsed.select(*[exp.to_column(c) for c in new_columns], append=True, copy=False)

    @staticmethod
    def remove_where_clause(parsed: exp.Expression) -> exp.Expression:
        return parsed.transform(lambda node: None if isinstance(node, exp.Where) else node)

    @staticmethod
    def get_where_columns_qualified(sql: str, dialect: str = "duckdb") -> Set[str]:
        where = sqlglot.parse_one(sql, dialect=dialect).find(exp.Where)
        if not where:
            return set()
        return set(f"{col.table or ''}.{col.name}" for col in where.find_all(exp.Column))

    @staticmethod
    def get_existing_select_columns_qualified(sql: str, dialect: str = "duckdb") -> Set[str]:
        select = sqlglot.parse_one(sql, dialect=dialect).find(exp.Select)
        if not select:
            return set()
        return set(
            f"{col.table}.{col.name}" if col.table else col.name
            for expression in select.expressions
            for col in expression.find_all(exp.Column)
        )

    @staticmethod
    def qualify_sql_columns(sql_query: str, schema: dict) -> str:
        return qualify(sqlglot.parse_one(sql_query), schema=schema, quote_identifiers=False).sql()
