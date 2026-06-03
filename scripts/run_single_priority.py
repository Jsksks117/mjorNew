import os
import sys
import pathlib
import pandas as pd
import numpy as np

# Ensure project root on sys.path before importing local modules
ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.module1_schema_parser import parse_schema
from modules.module2_privacy_allocator import allocate_privacy
from modules.module3_synthesis_engine import DPMultiTableSynthesizer
from modules.module5_evaluation_engine import evaluate_synthetic_quality, _pick_target_table_and_col

DATADIR = os.path.join(ROOT, "data", "artificial_relational_test")

# Load tables
files = [f for f in os.listdir(DATADIR) if f.endswith('.csv')]
real_tables = {}
for f in files:
    path = os.path.join(DATADIR, f)
    base = os.path.splitext(f)[0]
    name = base.replace('confidential_', '').replace('-', '_').replace(' ', '_').title()
    real_tables[name] = pd.read_csv(path)

schema_info = parse_schema(real_tables)

target_table, target_col = _pick_target_table_and_col(real_tables)
print(f"Target: {target_table}.{target_col}")

epsilon = 1.0
alloc_result = allocate_privacy(schema_info['schema_def'], total_epsilon=epsilon, priority_table=target_table, priority_factor=1.8)
allocation = alloc_result['epsilon_allocation']

synth = DPMultiTableSynthesizer(epsilon=epsilon, seed=42, focus_runtime_threshold_seconds=90.0)
synth_tables = synth.generate(
    real_tables=real_tables,
    schema_def=schema_info['schema_def'],
    primary_keys=schema_info['primary_keys'],
    relationships=schema_info['relationships'],
    num_rows=300,
    epsilon_allocation=allocation,
    focus_table=target_table,
    table_row_counts={table_name: len(df) for table_name, df in real_tables.items()},
)

metrics = evaluate_synthetic_quality(real_tables, synth_tables, schema_info['relationships'])
print('TSTR:', metrics['tstr'])
print('Summary:', metrics['summary'])
