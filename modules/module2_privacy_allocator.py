from __future__ import annotations

from typing import Dict, List

from schema_budget_allocator import SchemaBudgetAllocator


def allocate_privacy(
    schema_def: Dict[str, List[str]],
    total_epsilon: float,
    priority_table: str | None = None,
    priority_factor: float = 1.0,
) -> Dict[str, object]:
    """Allocate privacy budget across tables.

    Args:
        schema_def: Schema definition mapping table -> list of parent tables.
        total_epsilon: Total epsilon budget.
        priority_table: Optional table name to prioritize in allocation.
        priority_factor: Multiplicative factor for the priority table.
    """
    allocator = SchemaBudgetAllocator(schema=schema_def, total_epsilon=total_epsilon)
    return allocator.run(priority_table=priority_table, priority_factor=priority_factor)
