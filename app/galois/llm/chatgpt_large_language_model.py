from .large_language_model import LargeLanguageModel

import os
from openai import OpenAI
from typing import Optional, List, Dict


class ChatGPTLargeLanguageModel(LargeLanguageModel):
    """
    An implementation of LLMInterface that uses OpenAI’s Chat Completions API
    to send natural language queries and get responses.
    """

    def __init__(
            self,
            key: str,
            temperature: float,
            system_prompt: str,
            user_prompt: str,
            model: str,
            max_tokens: Optional[int] = None,
    ):
        """
        Initialize the ChatGPT LLM wrapper.

        Parameters
        ----------
        model : str
            The OpenAI model to use (e.g. "gpt-3.5-turbo", "gpt-4"). Default "gpt-3.5-turbo".
        system_prompt : Optional[str]
            A system-level prompt to set context/behavior (e.g. “You are a helpful assistant.”)
        max_tokens : Optional[int]
            Maximum tokens to generate in the response (None means default).
        temperature : float
            Sampling temperature (higher = more random). Default 0.0 for deterministic behavior.
        key : Optional[str]
            If provided, use this API key; otherwise OpenAI will use environment variable.
        """
        # Instantiate OpenAI client
        self._client = OpenAI(api_key=key)
        self.model = model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def send_query(self, query: str, db_description: str) -> tuple[str, int]:
        """
        Send the query to OpenAI's ChatCompletion endpoint and return the response text split by lines
        along with token usage information.

        Parameters
        ----------
        query : str
            The user's natural language query (prompt).
        db_description : str
            The database description.

        Returns
        -------
        tuple[List[str], Dict[str, int]]
            A tuple containing:
            - List of strings (response split by newlines)
            - Dictionary with token usage information

        Raises
        ------
        RuntimeError
            If the API call fails or no valid response is returned.
        """
        # Build messages
        replacements = {'SQL_QUERY': query, 'DB_DESCRIPTION': db_description}
        messages = [
            {"role": "system", "content": self.system_prompt.format(**replacements)},
            {"role": "user", "content": self.user_prompt.format(**replacements)}
        ]

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        return response.choices[0].message.content.strip(), response.usage.total_tokens
