import os
import time
import sys
import pathlib
import pandas as pd
import numpy as np

# Ensure project root is on sys.path so local modules can be imported
ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.module1_schema_parser import parse_schema
from modules.module2_privacy_allocator import allocate_privacy
from modules.baseline_uniform_allocator import UniformBudgetAllocator
from modules.module3_synthesis_engine import DPMultiTableSynthesizer
from modules.module5_evaluation_engine import evaluate_synthetic_quality, _pick_target_table_and_col

DATADIR = os.path.join(ROOT, "data", "artificial_relational_test")
RESULTS_DIR = "research_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load tables
files = [f for f in os.listdir(DATADIR) if f.endswith('.csv')]
real_tables = {}
for f in files:
    path = os.path.join(DATADIR, f)
    base = os.path.splitext(f)[0]
    name = base.replace('confidential_', '').replace('-', '_').replace(' ', '_').title()
    real_tables[name] = pd.read_csv(path)

# Epsilons smaller set to limit runtime
epsilon_values = [0.1, 1.0, 5.0]
allocators = {
    "Graph": allocate_privacy,
    "Uniform": UniformBudgetAllocator(),
}

all_results = []
for epsilon in epsilon_values:
    for allocator_name, allocator in allocators.items():
        print(f"Running epsilon={epsilon}, allocator={allocator_name}")
        t0 = time.time()
        schema_info = parse_schema(real_tables)
        target_table, target_col = _pick_target_table_and_col(real_tables)

        if allocator_name == "Uniform":
            allocation = allocator.allocate(schema_info["schema_def"], epsilon)
        else:
            alloc_result = allocator(schema_info["schema_def"], epsilon, priority_table=target_table, priority_factor=1.6)
            allocation = alloc_result["epsilon_allocation"]

        synthesizer = DPMultiTableSynthesizer(epsilon=epsilon, seed=42, focus_runtime_threshold_seconds=90.0)
        synth_tables = synthesizer.generate(
            real_tables=real_tables,
            schema_def=schema_info["schema_def"],
            primary_keys=schema_info["primary_keys"],
            relationships=schema_info["relationships"],
            num_rows=300,
            epsilon_allocation=allocation,
            focus_table=target_table,
            focus_target_col=target_col,
            table_row_counts={table_name: len(df) for table_name, df in real_tables.items()},
        )

        metrics = evaluate_synthetic_quality(real_tables, synth_tables, schema_info["relationships"])
        runtime = time.time() - t0

        result = {
            "epsilon": epsilon,
            "allocator": allocator_name,
            "runtime_sec": runtime,
            "ks_score": metrics["summary"].get("average_ks_score", np.nan),
            "tstr_accuracy": metrics["tstr"].get("TSTR_Accuracy", np.nan) * 100 if metrics["tstr"] else np.nan,
            "tstr_auc": metrics["tstr"].get("TSTR_AUC", np.nan) if metrics["tstr"] else np.nan,
            "cardinality_error": metrics["summary"].get("average_cardinality_error", np.nan),
            "fk_violation_rate": metrics["summary"].get("average_fk_violation_rate", np.nan),
        }
        all_results.append(result)
        print(f"Completed: TSTR Acc={result['tstr_accuracy']:.1f}% KS={result['ks_score']:.3f}")

results_df = pd.DataFrame(all_results)
results_csv = os.path.join(RESULTS_DIR, "epsilon_sweep_artificial_priority.csv")
results_df.to_csv(results_csv, index=False)
print(f"Saved results: {results_csv}")
