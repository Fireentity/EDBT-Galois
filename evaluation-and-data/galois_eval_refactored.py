#!/usr/bin/env python3
"""
GALOIS metrics evaluator - Refactored with never-nesting pattern.

Evaluates LLM-as-database results against ground truth using:
- Cell-level metrics (exact or similarity-based F1)
- Cardinality matching
- Tuple constraint satisfaction
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from collections import Counter

import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import precision_recall_fscore_support


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class TableData:
    """Represents a table with columns and rows."""
    columns: list[str]
    rows: list[list[Any]]

    @property
    def is_empty(self) -> bool:
        return len(self.rows) == 0


@dataclass
class QueryMetrics:
    """Metrics for a single query evaluation."""
    f1_cell: float
    cardinality: float
    tuple_constraint: float
    tokens: Optional[float] = None
    time_seconds: Optional[float] = None

    @property
    def average_score(self) -> float:
        return (self.f1_cell + self.cardinality + self.tuple_constraint) / 3.0


@dataclass
class DatasetMetrics:
    """Aggregated metrics for a dataset."""
    name: str
    f1_cell: float
    cardinality: float
    tuple_constraint: float
    avg_score: float
    num_queries: int
    total_tokens: Optional[float] = None
    avg_time: Optional[float] = None


# ============================================================================
# TEXT NORMALIZATION
# ============================================================================

class TextNormalizer:
    """Normalizes cell values for comparison."""

    @staticmethod
    def normalize(value: Any) -> str:
        """Normalize a cell value to comparable string format."""
        text = str(value).strip().lower()
        text = text.replace("\n", "")
        text = TextNormalizer._expand_abbreviations(text)
        text = TextNormalizer._normalize_numbers(text)
        return text

    @staticmethod
    def _expand_abbreviations(text: str) -> str:
        """Expand million/billion/thousand abbreviations."""
        import re

        replacements = [
            (r'(\d+(?:\.\d+)?)\s*million', lambda m: f"{float(m.group(1)) * 1_000_000:.0f}"),
            (r'(\d+(?:\.\d+)?)\s*billion', lambda m: f"{float(m.group(1)) * 1_000_000_000:.0f}"),
            (r'(\d+(?:\.\d+)?)\s*thousand', lambda m: f"{float(m.group(1)) * 1_000:.0f}"),
        ]

        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        return text

    @staticmethod
    def _normalize_numbers(text: str) -> str:
        """Normalize numeric values."""
        import re

        text = text.replace(",", "")

        if re.match(r'^-?\d+\.\d+$', text.strip()):
            return f"{float(text):.2f}"

        if re.match(r'^-?\d+$', text.strip()):
            return f"{float(text):.0f}"

        return text


# ============================================================================
# SIMILARITY CALCULATION
# ============================================================================

class SimilarityCalculator:
    """Calculates similarity between cell values."""

    @staticmethod
    def are_similar(expected: str, actual: str, threshold: float = 0.1) -> bool:
        """Check if two values are similar within threshold."""
        if SimilarityCalculator._try_numeric_similarity(expected, actual, threshold):
            return True

        return SimilarityCalculator._try_string_similarity(expected, actual, threshold)

    @staticmethod
    def _try_numeric_similarity(expected: str, actual: str, threshold: float) -> bool:
        """Check numeric similarity (±10% by default)."""
        try:
            exp_val = float(expected.replace(",", "."))
            act_val = float(actual.replace(",", "."))

            if exp_val == 0.0:
                return abs(act_val) <= 0.1

            relative_diff = abs((exp_val - act_val) / exp_val)
            return relative_diff <= threshold

        except (ValueError, ZeroDivisionError):
            return False

    @staticmethod
    def _try_string_similarity(expected: str, actual: str, threshold: float) -> bool:
        """Check string similarity using Levenshtein distance."""
        max_distance = int(len(expected) * threshold)

        if abs(len(expected) - len(actual)) > max_distance:
            return False

        distance = Levenshtein.distance(expected, actual)
        return distance <= max_distance


# ============================================================================
# FILE I/O
# ============================================================================

class TableLoader:
    """Loads tables from CSV or JSON files."""

    @staticmethod
    def load(file_path: Path) -> TableData:
        """Load table from file."""
        if not file_path.exists():
            return TableData(columns=[], rows=[])

        suffix = file_path.suffix.lower()

        if suffix == ".csv":
            return TableLoader._load_csv(file_path)

        if suffix == ".json":
            return TableLoader._load_json(file_path)

        raise ValueError(f"Unsupported file type: {suffix}")

    @staticmethod
    def _load_csv(file_path: Path) -> TableData:
        """Load CSV file using pandas."""
        df = pd.read_csv(file_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
        columns = df.columns.tolist()
        rows = df.values.tolist()
        return TableData(columns=columns, rows=rows)

    @staticmethod
    def _load_json(file_path: Path) -> TableData:
        """Load JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict) and "result_set" in data:
            data = data["result_set"]

        return TableLoader._parse_json_structure(data)

    @staticmethod
    def _parse_json_structure(data: Any) -> TableData:
        """Parse various JSON table structures."""
        if isinstance(data, dict):
            if "columns" in data and "rows" in data:
                return TableData(columns=data["columns"], rows=data["rows"])

            if "data" in data:
                data = data["data"]

        if isinstance(data, list) and data:
            if isinstance(data[0], dict):
                df = pd.DataFrame(data)
                return TableData(columns=df.columns.tolist(), rows=df.values.tolist())

            if isinstance(data[0], list):
                columns = [f"c{i}" for i in range(len(data[0]))]
                return TableData(columns=columns, rows=data)

        return TableData(columns=[], rows=[])


# ============================================================================
# METRICS CALCULATION
# ============================================================================

class MetricsCalculator:
    """Calculates evaluation metrics."""

    def __init__(self, cell_mode: str = "exact", tuple_mode: str = "constraint"):
        self.cell_mode = cell_mode
        self.tuple_mode = tuple_mode
        self.normalizer = TextNormalizer()
        self.similarity = SimilarityCalculator()

    def evaluate(self, ground_truth: TableData, prediction: TableData) -> QueryMetrics:
        """Evaluate prediction against ground truth."""
        f1_cell = self._calculate_cell_f1(ground_truth, prediction)
        cardinality = self._calculate_cardinality(ground_truth, prediction)
        tuple_score = self._calculate_tuple_score(ground_truth, prediction)

        return QueryMetrics(
            f1_cell=f1_cell,
            cardinality=cardinality,
            tuple_constraint=tuple_score
        )

    def _calculate_cell_f1(self, gt: TableData, pred: TableData) -> float:
        """Calculate cell-level F1 score."""
        gt_cells = self._extract_cells(gt)
        pred_cells = self._extract_cells(pred)

        if not gt_cells and not pred_cells:
            return 1.0

        if not gt_cells or not pred_cells:
            return 0.0

        if self.cell_mode == "exact":
            return self._f1_exact(gt_cells, pred_cells)

        return self._f1_similarity(gt_cells, pred_cells)

    def _extract_cells(self, table: TableData) -> set[str]:
        """Extract normalized cell values."""
        cells = set()
        for row in table.rows:
            for cell in row:
                cells.add(self.normalizer.normalize(cell))
        return cells

    def _f1_exact(self, gt_cells: set[str], pred_cells: set[str]) -> float:
        """Calculate exact match F1."""
        if gt_cells == pred_cells:
            return 1.0

        intersection = len(gt_cells & pred_cells)
        precision = intersection / len(pred_cells)
        recall = intersection / len(gt_cells)

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def _f1_similarity(self, gt_cells: set[str], pred_cells: set[str]) -> float:
        """Calculate similarity-based F1."""
        gt_list = list(gt_cells)
        pred_list = list(pred_cells)

        precision_matches = sum(
            1 for pred in pred_list 
            if any(self.similarity.are_similar(gt, pred) for gt in gt_list)
        )

        recall_matches = sum(
            1 for gt in gt_list 
            if any(self.similarity.are_similar(gt, pred) for pred in pred_list)
        )

        precision = precision_matches / len(pred_list)
        recall = recall_matches / len(gt_list)

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def _calculate_cardinality(self, gt: TableData, pred: TableData) -> float:
        """Calculate cardinality score."""
        gt_count = len(gt.rows)
        pred_count = len(pred.rows)

        if gt_count == 0 and pred_count == 0:
            return 1.0

        if gt_count == 0 or pred_count == 0:
            return 0.0

        return min(gt_count, pred_count) / max(gt_count, pred_count)

    def _calculate_tuple_score(self, gt: TableData, pred: TableData) -> float:
        """Calculate tuple constraint score."""
        if self.tuple_mode == "constraint":
            return self._tuple_exact(gt, pred)

        return self._tuple_similarity(gt, pred)

    def _tuple_exact(self, gt: TableData, pred: TableData) -> float:
        """Calculate exact tuple matching."""
        gt_tuples = self._normalize_rows(gt)
        pred_tuples = self._normalize_rows(pred)

        gt_counter = Counter(gt_tuples)
        pred_counter = Counter(pred_tuples)

        if not gt_counter and not pred_counter:
            return 1.0

        if not gt_counter:
            return 0.0

        matches = sum(1 for row, count in gt_counter.items() if pred_counter.get(row) == count)
        return matches / len(gt_counter)

    def _tuple_similarity(self, gt: TableData, pred: TableData) -> float:
        """Calculate similarity-based tuple matching."""
        gt_tuples = self._normalize_rows(gt)
        pred_tuples = self._normalize_rows(pred)

        gt_counter = Counter(gt_tuples)
        pred_counter = Counter(pred_tuples)

        if not gt_counter and not pred_counter:
            return 1.0

        if not gt_counter:
            return 0.0

        matches = 0
        for gt_row, gt_count in gt_counter.items():
            for pred_row, pred_count in pred_counter.items():
                if gt_count == pred_count and self._rows_similar(gt_row, pred_row):
                    matches += 1
                    break

        return matches / len(gt_counter)

    def _normalize_rows(self, table: TableData) -> list[tuple[str, ...]]:
        """Normalize all rows in table."""
        return [
            tuple(self.normalizer.normalize(cell) for cell in row)
            for row in table.rows
        ]

    def _rows_similar(self, row1: tuple[str, ...], row2: tuple[str, ...]) -> bool:
        """Check if two rows are similar."""
        if len(row1) != len(row2):
            return False

        return all(
            cell1 == cell2 or self.similarity.are_similar(cell1, cell2)
            for cell1, cell2 in zip(row1, row2)
        )


# ============================================================================
# DATASET EVALUATION
# ============================================================================

class DatasetEvaluator:
    """Evaluates a complete dataset."""

    def __init__(self, calculator: MetricsCalculator):
        self.calculator = calculator
        self.loader = TableLoader()

    def evaluate_dataset(
        self,
        dataset_name: str,
        ground_truth_dir: Path,
        submission_dir: Optional[Path]
    ) -> DatasetMetrics:
        """Evaluate all queries in a dataset."""
        if not submission_dir:
            return DatasetMetrics(
                name=dataset_name,
                f1_cell=0.0,
                cardinality=0.0,
                tuple_constraint=0.0,
                avg_score=0.0,
                num_queries=0
            )

        query_results = self._evaluate_all_queries(ground_truth_dir, submission_dir)

        if not query_results:
            return DatasetMetrics(
                name=dataset_name,
                f1_cell=0.0,
                cardinality=0.0,
                tuple_constraint=0.0,
                avg_score=0.0,
                num_queries=0
            )

        return self._aggregate_results(dataset_name, query_results)

    def _evaluate_all_queries(
        self,
        gt_dir: Path,
        sub_dir: Path
    ) -> list[QueryMetrics]:
        """Evaluate all query files."""
        results = []

        for gt_file in gt_dir.glob("*"):
            if gt_file.suffix.lower() not in [".csv", ".json"]:
                continue

            pred_file = self._find_prediction_file(sub_dir, gt_file)

            if not pred_file:
                continue

            gt_table = self.loader.load(gt_file)
            pred_table = self.loader.load(pred_file)

            metrics = self.calculator.evaluate(gt_table, pred_table)
            results.append(metrics)

        return results

    def _find_prediction_file(self, sub_dir: Path, gt_file: Path) -> Optional[Path]:
        """Find corresponding prediction file."""
        pred_path = sub_dir / gt_file.name

        if pred_path.exists():
            return pred_path

        alternate_ext = ".json" if gt_file.suffix == ".csv" else ".csv"
        alternate_path = sub_dir / (gt_file.stem + alternate_ext)

        if alternate_path.exists():
            return alternate_path

        return None

    def _aggregate_results(
        self,
        dataset_name: str,
        results: list[QueryMetrics]
    ) -> DatasetMetrics:
        """Aggregate query results into dataset metrics."""
        n = len(results)

        return DatasetMetrics(
            name=dataset_name,
            f1_cell=sum(r.f1_cell for r in results) / n,
            cardinality=sum(r.cardinality for r in results) / n,
            tuple_constraint=sum(r.tuple_constraint for r in results) / n,
            avg_score=sum(r.average_score for r in results) / n,
            num_queries=n
        )


# ============================================================================
# OUTPUT FORMATTING
# ============================================================================

class OutputFormatter:
    """Formats evaluation results for output."""

    @staticmethod
    def format_table(results: list[DatasetMetrics]) -> None:
        """Format results as ASCII table."""
        headers = ["Dataset", "F1-Cell", "Cardinality", "Tuple Constr.", "AVG-Score", "#Queries"]

        rows = [
            [
                r.name,
                f"{r.f1_cell:.3f}",
                f"{r.cardinality:.3f}",
                f"{r.tuple_constraint:.3f}",
                f"{r.avg_score:.3f}",
                str(r.num_queries)
            ]
            for r in results
        ]

        OutputFormatter._print_ascii_table(headers, rows)

    @staticmethod
    def format_csv(results: list[DatasetMetrics]) -> None:
        """Format results as CSV."""
        writer = csv.writer(sys.stdout)
        writer.writerow(["Dataset", "F1-Cell", "Cardinality", "Tuple Constr.", "AVG-Score", "#Queries"])

        for r in results:
            writer.writerow([
                r.name,
                f"{r.f1_cell:.3f}",
                f"{r.cardinality:.3f}",
                f"{r.tuple_constraint:.3f}",
                f"{r.avg_score:.3f}",
                r.num_queries
            ])

    @staticmethod
    def format_json(results: list[DatasetMetrics]) -> None:
        """Format results as JSON."""
        output = {
            r.name: {
                "F1-Cell": r.f1_cell,
                "Cardinality": r.cardinality,
                "Tuple-Constraint": r.tuple_constraint,
                "AVG-Score": r.avg_score,
                "#Queries": r.num_queries
            }
            for r in results
        }
        print(json.dumps(output, indent=2))

    @staticmethod
    def _print_ascii_table(headers: list[str], rows: list[list[str]]) -> None:
        """Print ASCII-formatted table."""
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))

        def print_separator():
            print("+" + "+".join("-" * (w + 2) for w in widths) + "+")

        def print_row(cells):
            print("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |")

        print_separator()
        print_row(headers)
        print_separator()
        for row in rows:
            print_row(row)
        print_separator()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def find_datasets(root: Path, allowed: Optional[set[str]] = None) -> dict[str, Path]:
    """Find all dataset directories."""
    datasets = {}

    for path in root.iterdir():
        if not path.is_dir():
            continue

        if allowed and path.name not in allowed:
            continue

        datasets[path.name] = path

    return datasets


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="GALOIS metrics evaluator - compare LLM results with ground truth"
    )
    parser.add_argument("--ground", required=True, type=Path, help="Ground truth directory")
    parser.add_argument("--submissions", required=True, type=Path, help="Submissions directory")
    parser.add_argument("--datasets", nargs="*", help="Specific datasets to evaluate")
    parser.add_argument(
        "--cell-metric",
        choices=["exact", "similarity"],
        default="exact",
        help="Cell comparison mode"
    )
    parser.add_argument(
        "--tuple-metric",
        choices=["constraint", "similarity"],
        default="constraint",
        help="Tuple comparison mode"
    )
    parser.add_argument(
        "--format",
        choices=["table", "csv", "json"],
        default="table",
        help="Output format"
    )

    args = parser.parse_args()

    # Setup
    allowed_datasets = set(args.datasets) if args.datasets else None
    gt_datasets = find_datasets(args.ground, allowed_datasets)
    sub_datasets = find_datasets(args.submissions, allowed_datasets)

    if not gt_datasets:
        print("Error: No datasets found in ground truth directory", file=sys.stderr)
        sys.exit(1)

    # Evaluate
    calculator = MetricsCalculator(cell_mode=args.cell_metric, tuple_mode=args.tuple_metric)
    evaluator = DatasetEvaluator(calculator)

    results = []
    for dataset_name in sorted(gt_datasets.keys()):
        gt_dir = gt_datasets[dataset_name]
        sub_dir = sub_datasets.get(dataset_name)

        metrics = evaluator.evaluate_dataset(dataset_name, gt_dir, sub_dir)
        results.append(metrics)

    # Output
    formatter = OutputFormatter()

    if args.format == "table":
        formatter.format_table(results)
    elif args.format == "csv":
        formatter.format_csv(results)
    elif args.format == "json":
        formatter.format_json(results)


if __name__ == "__main__":
    main()
