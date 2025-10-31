## How we completed the task of 31/10/2025

The script build-ground-truth.sh sets up a clean, reproducible environment, ensures repository dependencies are present,
and runs a dedicated Docker Compose stack to generate ground-truth data, then shuts it down to leave the system idle.
Concretely, it first checks for a .env file and, if missing, copies .env.LOCAL to .env so that required environment
variables are defined before any container or service starts. Before launching the workload, it brings down the Compose
project defined in docker-compose.build-ground-truth.yml and removes orphan containers to clear any stale services.
Next, it brings the Compose project up, which runs the services defined for building or updating the ground-truth
artifacts.

The script build_ground_truth.py started by the container discovers all datasets within a specified data root directory,
creates a DuckDB schema for each dataset, imports all CSV files from that dataset into tables under the schema, runs
every SQL query defined in the dataset's queries file, and saves each query result as a separate JSON file in a
ground-truth output directory.

Finally, the stack is brought down once the run completes, stopping containers and cleaning transient resources while
leaving produced artifacts in volumes or bind-mounted paths, so that results remain available without keeping background
processes active.

## How to run the first task of 31/10/2025

The prerequisites are:

- Docker and Docker Compose installed
- Git (for submodules)

Run from the project root:

```bash
chmod +x ./build-ground-truth.sh && ./build-ground-truth.sh
```

## What we have done extra

> **IMPORTANT NOTE**  
> For this homework, we decided to divide our project into two parts. The first part includes all the mandatory requirements for the assignment and runs without any problems. The second part is the extra implementation we managed to complete within the given time. While the mandatory part works fine, we ran into an issue with the `run_batch_export.py` script from the project resources repository. The script contains an error that we couldn’t fix ourselves, so we plan to submit a pull request to resolve it. To make the extra part run properly, we removed the submodule and hardcoded the project resources repository into our project, including our fixes for the problematic script.


We have implemented the SQL baseline for GALOIS, allowing the system to execute queries using LLMs via a FastAPI server
and generate results according to the provied format. Using the tutor-provided evaluation scripts and ground truth
datasets, we can automatically assess our system’s outputs. The project is fully containerized with Docker and modularly
designed.

Run from the project root:

```bash
chmod +x ./run-galois.sh && ./run-galois.sh 
```

This single command will:

- Initialize the evaluation-and-data submodule
- Build and start the Docker containers
- Launch the FastAPI server on port 8000
- Execute all queries across datasets
- Run the evaluation and display results
- Clean up containers when complete

Results are saved in `evaluation-and-data/submissions`, and evaluation metrics (Table 2 of the paper) are displayed in
the terminal.

## Project Structure and Approach

The core logic resides in the `app/galois` directory, which is divided into main modules such as `llm` (for language
models), `query_executors` (for query execution), and `seeder` (for data loading). For each module, we have defined an
abstract interface (a base class) and provided one or more concrete implementations.

The choice of which specific implementation to use is not hardcoded; instead, it is managed externally through the
`config.json` file. At startup, the application (`py_galois.py`) reads this file and uses Pydantic configuration
classes (defined in `galois/config`) to dynamically instantiate the correct objects, such as selecting `chatgpt` as the
`llm` or `simple` as the `query_executor`. This design allows us to easily add or replace components, like a new LLM
provider or a different database type, by simply modifying the JSON file without altering the main code.

For the evaluation-and-data directory, we chose to use a Git submodule. This decision was motivated by the fact that
this folder contains the code provided by the tutor for running the evaluation, along with all the test datasets (like
MOVIES, PRESIDENTS, GEO). Keeping this code as a separate, "nested" repository allows us to maintain a clear distinction
between our application logic (app) and the evaluation logic. This way, if the tutor updates the evaluation scripts or
data, we can pull in those changes in a controlled manner simply by updating the submodule, which is exactly what the
run-galois.sh script does with the git submodule update command.

For Python dependency management, we adopted an approach that ensures environment reproducibility. Instead of manually
editing the `requirements.txt` file, we only declare our direct, high-level dependencies in the `requirements.in` file.

The `requirements.txt` file, which contains the complete, locked list of all dependencies and sub-dependencies with
their exact versions, is generated automatically. To update this file after modifying `requirements.in`, one must run
the `update-requirements.sh` script. This script uses `pip-compile` to resolve and "freeze" the entire dependency tree,
ensuring that all environments (development, testing, and production) use the exact same package versions.

To support development workflows, especially IDE features like linting and code completion, this project includes a
devcontainer configuration. The need for this arises because IDEs often require the project dependencies to be
installed (at least in a local virtual environment) to provide accurate analysis.

If you prefer not to install these libraries on your local machine, you can launch the devcontainer (tested with
PyCharm) and install the dependencies directly inside the container image. This setup is intended strictly for
development convenience. The system remains fully testable and runnable without using this specific devcontainer
workflow.

## SQL Baseline Prompt Template

System prompt

```
You are the storage layer for GALOIS, a database system that queries your internal knowledge using SQL.

### Your Role:
- Execute SQL queries against facts stored in your parametric knowledge
- Return ALL matching tuples in strict JSON format
- Never add explanations, comments, or text outside the JSON structure
- Use null for unknown values - do not estimate or hallucinate

### Output Requirements:
Return a JSON object with this exact structure:
{
  "results": [
    {"column1": value1, "column2": "value2"}
  ]
}

### Data Type Rules:
- Strings: use double quotes
- Numbers: no quotes
- Booleans: true/false (no quotes)
- Unknown values: null (no quotes)
- Dates: ISO 8601 format strings

### Important:
- Retrieve ALL tuples matching the query conditions
- If a condition cannot be evaluated, return empty results array
- Maintain data type consistency with the schema
```

User prompt:

```
Execute this SQL query using your internal knowledge:

{SQL_QUERY}

Database Schema:
{DB_DESCRIPTION}

Return only the JSON results object. No explanations.
```

## The main idea behind our system

The run-galois.sh script orchestrates the entire process using Docker Compose to start the services defined in the
docker-compose.yml file. This script first starts the app service , which executes the py_galois.py script with the
config.json file as an argument. The py_galois.py script loads the configuration and starts a FastAPI web server (
GaloisServer) that listens on port 8000, exposing a /query endpoint for query execution. Once the app server is active
and passes the health check , the run-galois.sh script starts the eval service. This second service first runs
run_batch_export.py , which sends POST requests containing SQL queries to the app server's /query endpoint and saves the
results. Subsequently, eval runs galois_eval.py to compare the obtained results with the expected ones (ground truth).
After eval finishes, the run-galois.sh script stops and removes the containers. The system design is modular and
configuration-based, as described in the README file. The core logic is divided into modules like llm, query_executors,
and seeder , each defined by an abstract interface (a base class). Concrete implementations are provided, such as
ChatGPTLargeLanguageModel or SimpleQueryExecutor. The choice of which implementation to use is defined in the
config.json file. At startup, the application (py_galois.py) reads this JSON file and uses Pydantic configuration
classes (defined in galois/config) to dynamically instantiate the correct objects. This allows changing components, like
the LLM model or database type, by only modifying the config.json file without altering the main code.

For now, the architecture implements a version of GALOIS without specific optimizations. Currently, the
SimpleQueryExecutor receives the SQL query and forwards it directly to the LLM implementation, such as
ChatGPTLargeLanguageModel. The LLM, guided by the system prompt defined in config.json , executes the SQL query based on
its internal parametric knowledge and returns the result set directly in JSON format. This approach was chosen precisely
for its modularity. In the future, we will implement the various optimizations planned by the GALOIS framework by
creating new classes that extend the existing abstract interfaces, like QueryExecutor or LargeLanguageModel. When these
new optimized implementations are ready, it will not be necessary to change the rest of the code: we will just need to
update the config.json file to make the application instantiate the new optimized implementations instead of the current
ones.
