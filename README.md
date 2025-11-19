## Graph Databases Course Main Path Project: Reimplementing the Galois System

### Abstract
This project presents a baseline reimplementation and evaluation of the Galois framework for executing declarative queries over Large Language Models (LLMs).
We build a containerised Python system that exposes a FastAPI endpoint, supports configuration-driven NL and SQL query profiles, and integrates multiple LLM models in JSON-mode and structured-output mode.
Using the official Galois project resources and the factual benchmark datasets, we compare NL and SQL baselines in terms of F1-Cell, Cardinality, Tuple-Constraint, AVG-Score, token usage, and response time.

### How to Run

### Team Members:

- Alberto Bottari
- Lorenzo Croce
- Fatemeh Mahvari

### Overview

The configuration JSON consists of a root object with a single field `profiles`, which is a mapping from profile
identifiers (strings) to `Profile` objects. Each `Profile` contains a `QueryExecutor`, which in turn contains an
`LlmConfig` describing the underlying model and its parameters.

### Root configuration

| Field      | Type                   | Description                                                                                          |
|------------|------------------------|------------------------------------------------------------------------------------------------------|
| `profiles` | `map<string, Profile>` | Mapping from profile identifier (e.g. `nl-json-mode-watsonx-granite-3-3-8B-instruct`) to a `Profile` |

### `Profile` type

| Field            | Type            | Description                                                                  |
|------------------|-----------------|------------------------------------------------------------------------------|
| `query_executor` | `QueryExecutor` | Configuration of the query execution strategy and associated language model. |

### `QueryExecutor` type

| Field  | Type                | Description                                                                                         |
|--------|---------------------|-----------------------------------------------------------------------------------------------------|
| `kind` | `QueryExecutorKind` | Execution mode that determines how the model is constrained, either JSON mode or structured-output. |
| `llm`  | `LlmConfig`         | Configuration of the underlying language model, API endpoint, and decoding parameters.              |

### `QueryExecutorKind` enum

| Value                 | Description                                                                                 |
|-----------------------|---------------------------------------------------------------------------------------------|
| `"json-mode"`         | The model is prompted to emit a JSON object directly, without an external schema validator. |
| `"structured-output"` | The model is wrapped by a structured-output layer that enforces a predefined JSON schema.   |

### `LlmConfig` type

| Field                | Type      | Description                                                                                                                                    |
|----------------------|-----------|------------------------------------------------------------------------------------------------------------------------------------------------|
| `kind`               | `LlmKind` | Identifier of the LLM integration backend (JSON mode vs structured-output).                                                                    |
| `api_key`            | `string`  | Secret authentication token used to access the remote Watsonx API.                                                                             |
| `temperature`        | `float`   | Sampling temperature controlling randomness of the model output; typically set to 0 for deterministic behavior in experiments.                 |
| `system_prompt`      | `string`  | Long system prompt specifying the model’s role (storage layer over parametric knowledge) and the exact JSON output schema and data-type rules. |
| `user_prompt`        | `string`  | User-facing prompt template containing placeholders such as `{SQL_QUERY}` and `{DB_DESCRIPTION}` that are filled at runtime.                   |
| `model`              | `ModelId` | Logical identifier of the Watsonx-hosted model.                                                                                                |
| `url`                | `string`  | Base URL of the model serving endpoint (e.g. `https://us-south.ml.cloud.ibm.com`).                                                             |
| `project_id`         | `string`  | Project or deployment identifier (UUID) used for scoping and billing on Watsonx.                                                               |
| `max_tokens`         | `integer` | Upper bound on the number of tokens generated for each response (e.g. `5000`).                                                                 |
| `repetition_penalty` | `float`   | Penalty factor discouraging repetition in the output, with typical values between `1.05` and `1.17`.                                           |

### `LlmKind` enum

| Value                         | Description                                                                                                |
|-------------------------------|------------------------------------------------------------------------------------------------------------|
| `"ibm-json-mode"`             | Watsonx JSON-mode integration where the model is prompted to emit JSON conforming to textual instructions. |
| `"ibm-structured-output"`     | Watsonx structured-output integration where the model is coupled with a schema-aware output validator.     |
| `"json-mode-generic"`         | Generic implementation for OpenAI models and other supporting only api_key for access                      |
| `"structured-output-generic"` | Generic implementation for OpenAI models and other supporting only api_key for access                      |

### `ModelId` enum

| Value                                      | Description                                                                                |
|--------------------------------------------|--------------------------------------------------------------------------------------------|
| `"GRANITE_3_3_8B_INSTRUCT"`                | Granite 3.3 8B instruction-tuned model used for natural language or SQL query execution.   |
| `"GRANITE_4_H_SMALL"`                      | Granite 4 high-small configuration model used in JSON-mode and structured-output profiles. |
| `"LLAMA_3_3_70B_INSTRUCT"`                 | Llama 3.3 70B instruction-tuned model served via Watsonx.                                  |
| `"LLAMA_4_MAVERICK_17B_128E_INSTRUCT_FP8"` | Llama 4 Maverick 17B 128E instruction-tuned model in FP8 precision.                        |
| `"MISTRAL_MEDIUM_2505"`                    | Mistral Medium 2505 model accessed through the same LLM configuration interface.           |
| `"GPT_4O"`                                 | OpenAI GPT-4O model.                                                                       |
| `"GPT_4O_2024_11_20"`                      | OpenAI GPT-4O (2024-11-20) model.                                                          |
| `"GPT_4O_2024_08_06"`                      | OpenAI GPT-4O (2024-08-06) model.                                                          |
| `"GPT_4O_2024_05_13"`                      | OpenAI GPT-4O (2024-05-13) model.                                                          |
| `"GPT_4O_MINI"`                            | OpenAI GPT-4O Mini model.                                                                  |
| `"GPT_4O_MINI_2024_07_18"`                 | OpenAI GPT-4O Mini (2024-07-18) model.                                                     |
| `"GPT_4_TURBO"`                            | OpenAI GPT-4 Turbo model.                                                                  |
| `"GPT_4_TURBO_2024_04_09"`                 | OpenAI GPT-4 Turbo (2024-04-09) model.                                                     |
| `"GPT_4_TURBO_PREVIEW"`                    | OpenAI GPT-4 Turbo Preview model.                                                          |
| `"GPT_4_0125_PREVIEW"`                     | OpenAI GPT-4 (0125 Preview) model.                                                         |
| `"GPT_4_1106_PREVIEW"`                     | OpenAI GPT-4 (1106 Preview) model.                                                         |
| `"GPT_35_TURBO"`                           | OpenAI GPT-3.5 Turbo model.                                                                |
| `"GPT_35_TURBO_0125"`                      | OpenAI GPT-3.5 Turbo (0125) model.                                                         |
| `"GPT_35_TURBO_1106"`                      | OpenAI GPT-3.5 Turbo (1106) model.                                                         |
| `"O3_MINI"`                                | O3 Mini model.                                                                             |
| `"O3_MINI_2025_01_31"`                     | O3 Mini (2025-01-31) model.                                                                |
| `"O4_MINI"`                                | O4 Mini model.                                                                             |