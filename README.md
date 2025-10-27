## Project Structure and Approach

The core logic resides in the `app/galois` directory, which is divided into main modules such as `llm` (for language models), `query_executors` (for query execution), and `seeder` (for data loading). For each module, we have defined an abstract interface (a base class) and provided one or more concrete implementations.

The choice of which specific implementation to use is not hardcoded; instead, it is managed externally through the `config.json` file. At startup, the application (`py_galois.py`) reads this file and uses Pydantic configuration classes (defined in `galois/config`) to dynamically instantiate the correct objects, such as selecting `chatgpt` as the `llm` or `simple` as the `query_executor`. This design allows us to easily add or replace components, like a new LLM provider or a different database type, by simply modifying the JSON file without altering the main code.

## Dependency Management

For Python dependency management, we adopted an approach that ensures environment reproducibility. Instead of manually editing the `requirements.txt` file, we only declare our direct, high-level dependencies in the `requirements.in` file.

The `requirements.txt` file, which contains the complete, locked list of all dependencies and sub-dependencies with their exact versions, is generated automatically. To update this file after modifying `requirements.in`, one must run the `update-requirements.sh` script. This script uses `pip-compile` to resolve and "freeze" the entire dependency tree, ensuring that all environments (development, testing, and production) use the exact same package versions.

## Development Environment
To support development workflows, especially IDE features like linting and code completion, this project includes a devcontainer configuration. The need for this arises because IDEs often require the project dependencies to be installed (at least in a local virtual environment) to provide accurate analysis.

If you prefer not to install these libraries on your local machine, you can launch the devcontainer (tested with PyCharm) and install the dependencies directly inside the container image. This setup is intended strictly for development convenience. The system remains fully testable and runnable without using this specific devcontainer workflow.