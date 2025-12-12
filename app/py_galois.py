#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from typing import Type, Any

from galois.config.profile_system_config import ProfileSystemConfig
from py_galois_server import GaloisServer


def load_config(config_path: str, config_class: Type[Any]) -> Any:
    """
    Load and deserialize a JSON configuration file into an instance of a specified class.

    This function reads a JSON file from the given path, validates that it contains
    a valid JSON object (dictionary), and initializes an instance of the provided
    configuration class using keyword unpacking (`**data`).

    This is particularly useful when working with dataclasses or Pydantic models
    that define a structured schema for your application configuration.

    Parameters
    ----------
    config_path : str
        The absolute or relative path to the configuration file (must be in JSON format).

    config_class : Type[Any]
        The class to which the configuration should be deserialized.
        Typically, this will be a dataclass, a Pydantic model, or a custom
        configuration class that accepts keyword arguments matching the
        JSON keys.

    Returns
    -------
    Any
        An instance of `config_class` initialized with the data read from the JSON file.

    Raises
    ------
    FileNotFoundError
        If the specified configuration file does not exist.

    ValueError
        If the file contents are not a valid JSON object (dictionary).

    json.JSONDecodeError
        If the file cannot be parsed as valid JSON.
    """

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file '{config_path}' does not exist.")

    with open(config_path, 'r', encoding='utf-8') as f:
        json_str = f.read()  # Read as string, not dict

    return config_class.model_validate_json(json_str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Starts the FastAPI server for query execution.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the JSON configuration file."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("HOST", "0.0.0.0"),
        help="Host address to bind to (default: env HOST or 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Port to bind to (default: env PORT or 8000)"
    )
    args = parser.parse_args()

    # Load configuration (auto-detects profile vs single config)
    config = load_config(args.config, ProfileSystemConfig)

    # Start server with all profiles loaded
    server = GaloisServer(config)
    server.start(host=args.host, port=args.port)
