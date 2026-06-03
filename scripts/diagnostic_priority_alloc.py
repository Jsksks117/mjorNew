import os
import sys
import pathlib
import pandas as pd

# Ensure project root is on sys.path so local modules can be imported when running this script
ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def _normalize_table_name(filename: str) -> str:
    base = os.path.splitext(filename)[0]
    base = base.replace("confidential_", "")
    base = base.replace("-", "_").replace(" ", "_")
    return base.title()
from modules.module1_schema_parser import parse_schema
from modules.module2_privacy_allocator import allocate_privacy

DATADIR = os.path.join("data", "artificial_relational_test")

files = [f for f in os.listdir(DATADIR) if f.endswith('.csv')]
real_tables = {}
for f in files:
    path = os.path.join(DATADIR, f)
    name = _normalize_table_name(f)
    real_tables[name] = pd.read_csv(path)

schema_info = parse_schema(real_tables)
print("Parsed schema tables:", list(schema_info['schema_def'].keys()))

# Pick evaluation target using module5 heuristic
from modules.module5_evaluation_engine import _pick_target_table_and_col
target_table, target_col = _pick_target_table_and_col(real_tables)
print(f"Evaluation target: {target_table}.{target_col}")

# Allocation without prioritization
no_priority = allocate_privacy(schema_info['schema_def'], total_epsilon=1.0)
print('\nAllocation (no priority):')
for t, e in no_priority['epsilon_allocation'].items():
    print(f"  {t}: {e:.4f}")

# Allocation with priority
with_priority = allocate_privacy(schema_info['schema_def'], total_epsilon=1.0, priority_table=target_table, priority_factor=1.6)
print('\nAllocation (priority on target):')
for t, e in with_priority['epsilon_allocation'].items():
    print(f"  {t}: {e:.4f}")

print('\nWeight multipliers:')
for t, w in with_priority['weights'].items():
    print(f"  {t}: {w:.4f}")

print('\nGeneration order:', with_priority['generation_order'])
