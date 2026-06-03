"""
Baseline Uniform Privacy Allocator.

This allocator serves as the control group: it divides the global epsilon budget
equally across all tables in the DAG, ignoring graph structure entirely.

Used to prove your Graph Allocator is superior through comparative benchmarks.
"""

from typing import Dict, List, Tuple


class UniformBudgetAllocator:
    """
    Uniform allocator: divide epsilon equally across all tables (baseline for comparison).
    
    This is intentionally naive—it's the control group. Your Graph Allocator
    should outperform this on downstream table quality (cardinality error, TSTR metrics).
    """
    
    def __init__(self):
        pass
    
    def allocate(
        self,
        schema_def: Dict[str, List[str]],
        global_epsilon: float
    ) -> Dict[str, float]:
        """
        Allocate epsilon equally to all tables.
        
        Args:
            schema_def: Dict mapping table_name → list of column names
            global_epsilon: Total privacy budget to distribute
        
        Returns:
            Dict mapping table_name → allocated epsilon
        """
        num_tables = len(schema_def)
        per_table_epsilon = global_epsilon / num_tables if num_tables > 0 else global_epsilon
        
        allocation = {table: per_table_epsilon for table in schema_def.keys()}
        
        total_allocated = sum(allocation.values())
        print(f"\n[BASELINE UNIFORM ALLOCATOR]")
        print(f"  Global epsilon: {global_epsilon:.4f}")
        print(f"  Num tables: {num_tables}")
        print(f"  Per-table epsilon: {per_table_epsilon:.4f}")
        print(f"  Total allocated: {total_allocated:.4f}")
        print(f"  Allocation: {allocation}")
        
        return allocation
    
    @staticmethod
    def get_allocation_metadata():
        """Metadata for this allocator (used in logging/comparison scripts)."""
        return {
            "name": "Uniform",
            "description": "Equal epsilon across all tables (baseline control group)",
            "uses_dag": False,
            "uses_fanout": False,
        }
