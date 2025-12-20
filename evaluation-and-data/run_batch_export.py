#!/usr/bin/env python3
import os
import json
import requests
import glob
import argparse
import subprocess
import logging
from pathlib import Path
from typing import Dict, Union, Literal, Annotated
from pydantic import BaseModel, Field
import time


class BaseExperiment(BaseModel):
    """Base class for all experiment types"""
    query_file: str = Field(..., description="Query file pattern")

    def get_endpoint(self, base_url: str) -> str:
        """Return the full endpoint URL for this experiment type"""
        raise NotImplementedError


class NLExperiment(BaseExperiment):
    """Natural Language experiment configuration"""
    kind: Literal['nl'] = 'nl'

    def get_endpoint(self, base_url: str) -> str:
        """Direct queries to /nl endpoint"""
        return f"{base_url}/nl"


class SQLExperiment(BaseExperiment):
    """SQL experiment configuration"""
    kind: Literal['sql'] = 'sql'

    def get_endpoint(self, base_url: str) -> str:
        """Direct queries to /sql endpoint"""
        return f"{base_url}/sql"


# Discriminated union: Pydantic automatically selects the correct subclass based on 'kind'
Experiment = Annotated[Union[NLExperiment, SQLExperiment], Field(discriminator='kind')]


class Config(BaseModel):
    experiments: Dict[str, Experiment]


def load_config(config_path):
    with open(config_path, 'r') as f:
        data = json.load(f)
    return Config(experiments=data)


def parse_queries(content):
    queries = {}
    parts = content.split('--query')
    for part in parts[1:]:
        lines = part.strip().split('\n', 1)
        query_num = lines[0].strip()
        query_text = lines[1].strip()
        queries[query_num] = query_text
    return queries


def find_file(dataset_path, pattern):
    matches = glob.glob(os.path.join(dataset_path, pattern))
    return matches[0] if matches else None


# Modified: add creational_queries argument
def send_query(endpoint, query, experiment, db_description, creational_queries):
    payload = {
        "query": query,
        "experiment": experiment,
        "db_description": db_description,
        "creational_queries": creational_queries
    }
    response = requests.post(endpoint, json=payload)
    return response.json()


def save_response(output_dir, query_num, response, response_time):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"query{query_num}.json")
    print(response)
    with open(output_file, 'w') as f:
        json.dump({ "result_set": response["rows"], "tokens": response["tokens"], "time": response_time}, f, indent=2)


# Modified: Read ingest_*.sql and pass as creational_queries
def process_experiment(dataset_path, dataset_name, experiment_name, exp_config: Experiment, base_url):
    query_file_path = find_file(dataset_path, exp_config.query_file)
    db_description_path = find_file(dataset_path, fr"*{dataset_name}.json")
    if not query_file_path:
        logging.warning(f"No query file found for {experiment_name} in {dataset_name}")
        return

    if not db_description_path:
        logging.warning(f"No database description file found for {experiment_name} in {dataset_name}")
        return

    with open(query_file_path, 'r') as f:
        content = f.read()

    with open(db_description_path, 'r') as f:
        db_description = f.read()

    # Collect all ingest_*.sql files and join their contents
    ingest_files = glob.glob(os.path.join(dataset_path, 'ingest_*.sql'))
    if ingest_files:
        creational_queries = "\n\n".join(open(f).read() for f in ingest_files)
    else:
        creational_queries = ""

    queries = parse_queries(content)
    output_dir = os.path.join("submissions", experiment_name, dataset_name.upper())

    # Use the discriminated union's method to get the correct endpoint
    endpoint = exp_config.get_endpoint(base_url)
    logging.info(f"Processing {experiment_name} ({exp_config.kind}) -> {endpoint}")

    for query_num, query_text in queries.items():
        # Modified: Pass creational_queries
        start_time = time.time()
        response = send_query(endpoint, query_text, experiment_name,
                              json.loads(db_description), creational_queries)
        end_time = time.time()
        save_response(output_dir, query_num, response, end_time - start_time)


def process_dataset(dataset_path, dataset_name, config, base_url):
    for experiment_name, exp_config in config.experiments.items():
        process_experiment(dataset_path, dataset_name, experiment_name, exp_config, base_url)


def evaluate_experiment(experiment_name, data_root):
    """Run galois_eval.py for a specific experiment"""
    logging.info(f"Evaluating experiment: {experiment_name}")

    submissions_path = os.path.join("submissions", experiment_name)

    if not os.path.exists(submissions_path):
        logging.warning(f"Submissions folder not found: {submissions_path}")
        return

    cmd = [
        "python3", "./galois_eval.py",
        "--ground", data_root,
        "--submissions", submissions_path,
    ]

    logging.info(" ".join(cmd))

    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    logging.info(result.stdout)


def main():
    parser = argparse.ArgumentParser(description="Process queries across multiple datasets")
    parser.add_argument("--ground_root", help="Path to the ground truth folder")
    parser.add_argument("--data_root", help="Path to the data folder containing datasets")
    parser.add_argument("--api_url", help="API endpoint URL for query submission")
    parser.add_argument("--config", default="experiment-config.json", help="Path to config JSON file (default: experiment-config.json)")

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    if not os.path.exists(args.data_root):
        logging.error(f"Data folder '{args.data_root}' does not exist")
        return 1

    if not os.path.exists(args.config):
        logging.error(f"Config file '{args.config}' does not exist")
        return 1

    config = load_config(args.config)
    datasets = [d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d))]
    logging.info(f"Found datasets: {datasets}")

    # Process all datasets
    for dataset_name in datasets:
        dataset_path = os.path.join(args.data_root, dataset_name)
        process_dataset(dataset_path, dataset_name, config, args.api_url)

    logging.info("All datasets processed successfully!")

    # Evaluate each experiment
    logging.info("Starting evaluation for all experiments...")

    for experiment_name in config.experiments.keys():
        evaluate_experiment(experiment_name, args.ground_root)

    logging.info("=" * 60)
    logging.info("All evaluations completed!")
    logging.info("=" * 60)

    return 0


if __name__ == "__main__":
    exit(main())
