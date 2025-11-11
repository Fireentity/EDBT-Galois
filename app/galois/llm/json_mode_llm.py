import json
from enum import Enum
from typing import Optional, Type, Tuple, List

logger = logging.getLogger(__name__)

class JsonModeModel(str, Enum):

    GPT_5_PRO = "gpt-5-pro"
    GPT_5 = "gpt-5"
    GPT_5_MINI = "gpt-5-mini"
    GPT_5_NANO = "gpt-5-nano"

    GPT_4_1 = "gpt-4.1"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1_NANO = "gpt-4.1-nano"

    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"

    O3 = "o3"
    O4_MINI = "o4-mini"
    O4_MINI_HIGH = "o4-mini-high"

    GPT_4 = "gpt-4"
    GPT_3_5_TURBO = "gpt-3.5-turbo"


class JsonModeLLM:

    def __init__(
            self,
            key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: str,
            max_tokens: Optional[int] = None,
    ):
        """Initialize the ChatGPT LLM wrapper with structured outputs support."""

        self._client = #TODO
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

        logger.info(
            "Initialized ChatGPT LLM: model=%s, temperature=%.2f, max_tokens=%s",
            model, temperature, max_tokens if max_tokens else "default"
        )

    def send_query(self, query: str, db_description: str, result_model: Type[BaseModel]) -> Tuple[List[BaseModel], int]:
        logger.info("Executing query: %s", query.strip())

        replacements = {
            'SQL_QUERY': query,
            'DB_DESCRIPTION': db_description,
            'SCHEMA_INFO': json.dumps(result_model.model_json_schema())
        }

        schema_info = result_model.model_json_schema()
        field_count = len(schema_info.get('properties', {}))
        logger.info("Expected output schema: %d field(s)", field_count)
        logger.info("Schema JSON:\n%s", json.dumps(schema_info, indent=2))

        messages = [
            {
                "role": "system",
                "content": self.system_prompt.format(**replacements)
            },
            {
                "role": "user",
                "content": self.user_prompt.format(**replacements)
            }
        ]

        # Build kwargs for API call depending on model support
        api_kwargs = {
            'model': self.model,
            'messages': messages,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'response_format': result_model
        }

        logger.debug("Formatted prompt - System: %s", messages[0]['content'])
        logger.debug("Formatted prompt - User: %s", messages[1]['content'])
        logger.info("Sending request to OpenAI API...")
        response = self._client.beta.chat.completions.parse(**api_kwargs)

        message = response.choices[0].message
        if hasattr(message, 'refusal') and message.refusal:
            logger.error("Model refused to respond: %s", message.refusal)
            raise RuntimeError(f"Model refused to respond: {message.refusal}")

        token_count = response.usage.total_tokens
        parsed_result = message.parsed
        result_count = len(parsed_result.results) if hasattr(parsed_result, 'results') else 0
        response_dict = parsed_result.model_dump() if hasattr(parsed_result, 'model_dump') else parsed_result.dict()
        logger.info("LLM Response JSON:\n%s", json.dumps(response_dict, indent=2))
        logger.info(
            "Query completed: %d result(s) returned, %d token(s) used",
            result_count, token_count
        )

        return parsed_result.results, token_count
