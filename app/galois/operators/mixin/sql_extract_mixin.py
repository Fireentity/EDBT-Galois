from typing import List, Optional, Dict

import sqlglot
import sqlglot.expressions as exp
from sqlglot.optimizer.qualify import qualify


class SQLExtractMixin:
    @staticmethod
    def get_all_columns(sql_query: str) -> set:
        parsed = sqlglot.parse_one(sql_query)
        columns = set()
        for column in parsed.find_all(exp.Column):
            columns.add(column.name)
        return columns

    @staticmethod
    def extract_base_query(sql_query: str) -> str:
        columns = SQLExtractMixin.get_all_columns(sql_query)
        parsed = sqlglot.parse_one(sql_query)
        if isinstance(parsed, exp.Select):
            parsed.args.pop('where', None)
            parsed.args.pop('having', None)
            parsed.args.pop('order', None)
            parsed.args.pop('limit', None)
            parsed.args.pop('offset', None)
            parsed.args['expressions'] = []
            for col in sorted(columns):
                parsed.select(exp.column(col), append=True, copy=False)
        return parsed.sql()

    @staticmethod
    def extract_tables_and_columns(sql_statement: str) -> Dict[str, List[str]]:
        parsed = sqlglot.parse_one(sql_statement)
        qualified = qualify(parsed, infer_schema=True, validate_qualify_columns=False)
        table_columns: Dict[str, List[str]] = {}
        for column in qualified.find_all(exp.Column):
            table_ref = column.table
            column_name = column.name
            if not table_ref:
                continue
            if table_ref not in table_columns:
                table_columns[table_ref] = []
            if column_name not in table_columns[table_ref]:
                table_columns[table_ref].append(column_name)
        return table_columns

    @staticmethod
    def extract_and_conditions(sql_query: str, dialect: Optional[str] = "duckdb") -> List[exp.Expression]:
        ast = sqlglot.parse_one(sql_query, dialect=dialect)
        where = ast.find(exp.Where)
        if not where:
            return []
        condition = where.this

        def flatten_ands(node: exp.Expression) -> List[exp.Expression]:
            if isinstance(node, exp.And):
                left_conditions = flatten_ands(node.left)
                right_conditions = flatten_ands(node.right)
                return left_conditions + right_conditions
            else:
                return [node]

        conditions = flatten_ands(condition)
        return conditions

    @staticmethod
    def rebuild_query_with_conditions(
        sql_query: str, selected_conditions: List[exp.Expression], dialect: Optional[str] = "duckdb"
    ) -> str:
        ast = sqlglot.parse_one(sql_query, dialect=dialect)
        where_clause = ast.find(exp.Where)
        if where_clause:
            ast.set("where", None)
        if not selected_conditions:
            return ast.sql()
        if len(selected_conditions) == 1:
            new_condition = selected_conditions[0].copy()
        else:
            new_condition = selected_conditions[0].copy()
            for cond in selected_conditions[1:]:
                new_condition = exp.And(this=new_condition, expression=cond.copy())
        ast.set("where", exp.Where(this=new_condition))
        return ast.sql()
