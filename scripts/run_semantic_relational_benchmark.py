from __future__ import annotations

import json
import os
import pathlib
import sys

import pandas as pd

ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.module1_schema_parser import parse_schema
from modules.module2_privacy_allocator import allocate_privacy
from modules.module3_synthesis_engine import DPMultiTableSynthesizer
from modules.module4_output_serializer import serialize_tables_to_zip
from modules.module5_evaluation_engine import evaluate_synthetic_quality, _pick_target_table_and_col
from generate_semantic_relational_dataset import generate_dataset, write_dataset


def load_tables(data_dir: str) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for filename in sorted(os.listdir(data_dir)):
        if not filename.endswith(".csv"):
            continue
        path = os.path.join(data_dir, filename)
        table_name = filename.replace("confidential_", "").replace(".csv", "")
        tables[table_name] = pd.read_csv(path)
    return tables


def main() -> int:
    data_dir = os.path.join(ROOT, "data", "semantic_relational_test")
    os.makedirs(data_dir, exist_ok=True)

    dataset = generate_dataset(seed=42)
    write_dataset(dataset, pathlib.Path(data_dir))

    real_tables = load_tables(data_dir)
    schema_info = parse_schema(real_tables)
    print("Detected tables:", list(schema_info["schema_def"].keys()))
    print("Primary keys:", schema_info["primary_keys"])
    print("Relationships:")
    for rel in schema_info["relationships"]:
        print("  ", rel)

    focus_table, focus_col = _pick_target_table_and_col(real_tables)
    print(f"Focus target for TSTR: {focus_table}.{focus_col}")

    allocation = allocate_privacy(schema_info["schema_def"], 8.0, priority_table=focus_table, priority_factor=1.5)
    print("Budget allocation:", allocation["epsilon_allocation"])

    synthesizer = DPMultiTableSynthesizer(epsilon=8.0, seed=42, focus_runtime_threshold_seconds=90.0)
    synth_tables = synthesizer.generate(
        real_tables=real_tables,
        schema_def=schema_info["schema_def"],
        primary_keys=schema_info["primary_keys"],
        relationships=schema_info["relationships"],
        num_rows=200,
        epsilon_allocation=allocation["epsilon_allocation"],
        focus_table=focus_table,
        focus_target_col=focus_col,
        table_row_counts={table_name: len(df) for table_name, df in real_tables.items()},
    )

    metrics = evaluate_synthetic_quality(real_tables, synth_tables, schema_info["relationships"])
    output_zip = serialize_tables_to_zip(synth_tables)
    zip_path = os.path.join(ROOT, "research_results", "semantic_relational_synth.zip")
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    with open(zip_path, "wb") as f:
        f.write(output_zip)

    results_path = os.path.join(ROOT, "research_results", "semantic_relational_benchmark.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("\nEvaluation summary:")
    print(json.dumps(metrics["summary"], indent=2))
    if metrics.get("tstr"):
        print("TSTR:", metrics["tstr"])
    print(f"Saved synthetic ZIP to {zip_path}")
    print(f"Saved metrics to {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())