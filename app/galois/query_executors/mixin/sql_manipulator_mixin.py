import sqlglot
from sqlglot.optimizer.qualify import qualify
from sqlglot import exp


class SQLManipulatorMixin:
    def extract_tables_and_columns(self, sql_statement):
        """Extract tables and their used columns from a SQL query."""
        parsed = sqlglot.parse_one(sql_statement)
        qualified = qualify(parsed, infer_schema=True, validate_qualify_columns=False)
        table_columns = {}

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

    def extract_table_aliases(self, sql_statement):
        """Extract table names and their aliases."""
        parsed = sqlglot.parse_one(sql_statement)
        alias_to_table = {}

        for table in parsed.find_all(exp.Table):
            table_name = table.name
            alias = table.alias_or_name
            alias_to_table[alias] = table_name

        return alias_to_table