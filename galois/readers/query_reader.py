class QueryReader:
    def read_queries(self, file_path: str) -> dict:
        queries = {}
        current_q = None
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("--query"):
                    current_q = line[2:].strip()
                    queries[current_q] = ""
                    continue
                if current_q:
                    queries[current_q] += line + " "
        return {k: v.strip() for k, v in queries.items()}
