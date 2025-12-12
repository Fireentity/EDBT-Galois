import sqlglot
import sqlglot.expressions as exp


class SQLAliasMixin:
    @staticmethod
    def _remove_table_aliases(sql_query: str) -> str:
        """
        Remove only table aliases from an SQL query:
        - Replace table aliases in column references with full table names
        - Remove table alias definitions from FROM and JOIN clauses
        - Keep all column aliases (AS ... ) unchanged
        """
        expression = sqlglot.parse_one(sql_query, dialect="duckdb")

        table_aliases = {}
        for table in expression.find_all(exp.Table):
            if table.alias:
                table_aliases[table.alias] = table.name

        for column in expression.find_all(exp.Column):
            if column.table and column.table in table_aliases:
                column.set("table", exp.to_identifier(table_aliases[column.table]))

        for table in expression.find_all(exp.Table):
            if table.alias:
                table.set("alias", None)

        return expression.sql(dialect="duckdb", pretty=False)

    @staticmethod
    def remove_aliases(sql_query: str) -> str:
        """
        Remove table and column aliases from a SQL query while preserving expressions.
        """
        sql_query = SQLAliasMixin._remove_table_aliases(sql_query)
        expression = sqlglot.parse_one(sql_query, dialect="duckdb")

        table_aliases = {}
        for table in expression.find_all(exp.Table):
            if table.alias:
                table_aliases[table.alias] = table.name

        column_alias_map = {}
        if isinstance(expression, exp.Select):
            for select_expr in expression.selects:
                if isinstance(select_expr, exp.Alias):
                    column_alias_map[select_expr.alias] = select_expr.this.copy()

        for column in expression.find_all(exp.Column):
            if column.table and column.table in table_aliases:
                column.set("table", exp.to_identifier(table_aliases[column.table]))

        def replace_alias_references(node):
            if isinstance(node, exp.Column):
                if not node.table and node.name in column_alias_map:
                    return column_alias_map[node.name].copy()
            return node

        expression = expression.transform(replace_alias_references)

        if isinstance(expression, exp.Select):
            new_selects = []
            for select_expr in expression.selects:
                if isinstance(select_expr, exp.Alias):
                    new_selects.append(select_expr.this)
                else:
                    new_selects.append(select_expr)
            expression.set("expressions", new_selects)

        for table in expression.find_all(exp.Table):
            if table.alias:
                table.set("alias", None)

        return expression.sql(dialect="duckdb")

    @staticmethod
    def extract_table_aliases(sql_statement: str):
        parsed = sqlglot.parse_one(sql_statement)
        aliases = {}
        for table in parsed.find_all(exp.Table):
            if table.alias:
                aliases[table.alias] = table.name
        return aliases
