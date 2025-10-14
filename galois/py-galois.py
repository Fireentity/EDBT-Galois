#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Type
import glob
import os
import uvicorn
import argparse
from galois.config.system_config import SystemConfig
from galois.py_galois_server import GaloisServer
import json
from typing import Type, Any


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

    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("The configuration file must contain a JSON object (key-value pairs).")

    return config_class(**data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avvia il server FastAPI per l'esecuzione di query.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Percorso al file di configurazione JSON."
    )
    args = parser.parse_args()

    config = load_config(args.config, SystemConfig)
    server = GaloisServer(config)
    server.start()
