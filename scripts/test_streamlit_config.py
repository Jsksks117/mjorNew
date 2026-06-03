"""Test CLI with exact Streamlit config: epsilon=1.0, 300 rows"""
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
    real_tables = load_tables(data_dir)
    schema_info = parse_schema(real_tables)
    
    focus_table, focus_col = _pick_target_table_and_col(real_tables)
    print(f"Focus target: {focus_table}.{focus_col}")
    
    # Match exact Streamlit config
    EPSILON = 1.0
    NUM_ROWS = 300
    
    allocation = allocate_privacy(schema_info["schema_def"], EPSILON, priority_table=focus_table, priority_factor=1.5)
    print(f"\nEpsilon: {EPSILON}")
    print(f"Rows per table: {NUM_ROWS}")
    print(f"Allocation: {allocation['epsilon_allocation']}")
    
    synthesizer = DPMultiTableSynthesizer(epsilon=EPSILON, seed=42, focus_runtime_threshold_seconds=90.0)
    print("\nGenerating synthetic data...")
    synth_tables = synthesizer.generate(
        real_tables=real_tables,
        schema_def=schema_info["schema_def"],
        primary_keys=schema_info["primary_keys"],
        relationships=schema_info["relationships"],
        num_rows=NUM_ROWS,
        epsilon_allocation=allocation["epsilon_allocation"],
        focus_table=focus_table,
        focus_target_col=focus_col,
        table_row_counts={table_name: len(df) for table_name, df in real_tables.items()},
    )
    
    # Check synthetic loyalty_tier
    if "customers" in synth_tables:
        synth_loyalty = synth_tables["customers"]["loyalty_tier"]
        print(f"\nSynthetic loyalty_tier unique: {sorted(synth_loyalty.unique())}")
        print(f"Synthetic loyalty_tier counts: {synth_loyalty.value_counts().to_dict()}")
    
    print("Evaluating...")
    metrics = evaluate_synthetic_quality(real_tables, synth_tables, schema_info["relationships"])
    
    print("\nResults:")
    print(f"  TSTR Accuracy: {metrics['tstr'].get('TSTR_Accuracy', 0):.1%}")
    print(f"  TSTR AUC: {metrics['tstr'].get('TSTR_AUC', 0):.4f}")
    print(f"  Avg KS: {metrics['summary'].get('average_ks_score', 0):.3f}")
    print(f"  Avg Cardinality Error: {metrics['summary'].get('average_cardinality_error', 0):.3f}")
    
    results_path = os.path.join(ROOT, "research_results", "test_streamlit_config.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    
    print(f"\nSaved to {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
