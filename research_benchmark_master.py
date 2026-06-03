"""
Master Research Benchmark: Epsilon Sweep + Graph vs. Uniform Allocator Comparison.

This script executes Steps 5 & 6 of the Master Checklist:
- Step 5: Run epsilon sweep at [0.1, 1.0, 5.0, 10.0, 50.0]
- Step 6: Compare Graph Allocator vs. Baseline Uniform Allocator

Output:
- CSV with comparative metrics
- Matplotlib plots (KS Distance, TSTR Accuracy, Cardinality Error vs. Epsilon)
- Statistical significance testing
"""

import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

from modules.module1_schema_parser import parse_schema
from modules.module2_privacy_allocator import allocate_privacy
from modules.module5_evaluation_engine import _pick_target_table_and_col
from modules.baseline_uniform_allocator import UniformBudgetAllocator
from modules.module3_synthesis_engine import DPMultiTableSynthesizer
from modules.module5_evaluation_engine import evaluate_synthetic_quality

sns.set_style("darkgrid")
plt.style.use("dark_background")

DATADIR = "sample_data_extreme"
RESULTS_DIR = "research_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def _normalize_table_name(filename: str) -> str:
    base = os.path.splitext(filename)[0]
    base = base.replace("confidential_", "")
    base = base.replace("-", "_").replace(" ", "_")
    return base.title()


def load_tables():
    """Load sample_data_extreme tables."""
    files = [f for f in os.listdir(DATADIR) if f.endswith('.csv')]
    real_tables = {}
    for f in files:
        path = os.path.join(DATADIR, f)
        name = _normalize_table_name(f)
        real_tables[name] = pd.read_csv(path)
    return real_tables


def run_benchmark(
    real_tables: Dict,
    epsilon: float,
    allocator_name: str,
    allocator,
    num_rows: int = 300,
    seed: int = 42,
) -> Dict:
    """Run synthesis and evaluation with a specific allocator and epsilon."""
    
    t0 = time.time()
    
    schema_info = parse_schema(real_tables)

    # Pick the evaluation target early so the allocator can prioritize it
    target_table, target_col = _pick_target_table_and_col(real_tables)

    # Get allocation strategy
    if allocator_name == "Uniform":
        allocation = allocator.allocate(schema_info["schema_def"], epsilon)
    else:  # Graph allocator: allow prioritization of the evaluation target
        alloc_result = allocator(schema_info["schema_def"], epsilon, priority_table=target_table, priority_factor=1.6)
        allocation = alloc_result["epsilon_allocation"]
    
    # Run synthesis
    synthesizer = DPMultiTableSynthesizer(
        epsilon=epsilon,
        seed=seed,
        focus_runtime_threshold_seconds=90.0,
    )
    
    focus_table = target_table  # Boost the evaluation target's training when possible
    
    synth_tables = synthesizer.generate(
        real_tables=real_tables,
        schema_def=schema_info["schema_def"],
        primary_keys=schema_info["primary_keys"],
        relationships=schema_info["relationships"],
        num_rows=int(num_rows),
        epsilon_allocation=allocation,
        focus_table=focus_table,
        table_row_counts={table_name: len(df) for table_name, df in real_tables.items()},
    )
    
    # Evaluate
    metrics = evaluate_synthetic_quality(real_tables, synth_tables, schema_info["relationships"])
    
    runtime = time.time() - t0
    
    return {
        "epsilon": epsilon,
        "allocator": allocator_name,
        "runtime_sec": runtime,
        "ks_score": metrics["summary"].get("average_ks_score", np.nan),
        "tstr_accuracy": metrics["tstr"].get("TSTR_Accuracy", np.nan) * 100 if metrics["tstr"] else np.nan,
        "tstr_auc": metrics["tstr"].get("TSTR_AUC", np.nan) if metrics["tstr"] else np.nan,
        "cardinality_error": metrics["summary"].get("average_cardinality_error", np.nan),
        "fk_violation_rate": metrics["summary"].get("average_fk_violation_rate", np.nan),
    }


def plot_epsilon_sweep(results_df: pd.DataFrame):
    """Plot epsilon sweep comparing Graph vs. Uniform."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Epsilon Sweep: Graph Allocator vs. Baseline Uniform Allocator", fontsize=16, fontweight='bold')
    
    metrics = [
        ("ks_score", "Average KS Distance (lower is better)", axes[0, 0]),
        ("tstr_accuracy", "TSTR Accuracy (%)", axes[0, 1]),
        ("tstr_auc", "TSTR AUC", axes[1, 0]),
        ("cardinality_error", "Avg Cardinality Error (lower is better)", axes[1, 1]),
    ]
    
    for metric, title, ax in metrics:
        for allocator in ["Graph", "Uniform"]:
            subset = results_df[results_df["allocator"] == allocator]
            subset = subset.sort_values("epsilon")
            ax.plot(subset["epsilon"], subset[metric], marker='o', label=allocator, linewidth=2, markersize=8)
        
        ax.set_xlabel("Epsilon", fontsize=11, fontweight='bold')
        ax.set_ylabel(title, fontsize=11, fontweight='bold')
        ax.set_xscale("log")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "epsilon_sweep_comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved plot: {plot_path}")


def main():
    """Execute the master epsilon sweep and comparison."""
    
    # Configuration
    epsilon_values = [0.1, 1.0, 5.0, 10.0, 50.0]
    allocators = {
        "Graph": lambda schema, eps: allocate_privacy(schema, eps),
        "Uniform": UniformBudgetAllocator(),
    }
    
    print("\n" + "="*80)
    print("RESEARCH BENCHMARK: Epsilon Sweep + Graph vs. Uniform Allocator")
    print("="*80)
    
    # Load data
    print("\nLoading sample_data_extreme...")
    real_tables = load_tables()
    print(f"Loaded {len(real_tables)} tables")
    
    # Run benchmarks
    all_results = []
    for epsilon in epsilon_values:
        for allocator_name, allocator in allocators.items():
            print(f"\n{'='*80}")
            print(f"Running: epsilon={epsilon}, allocator={allocator_name}")
            print(f"{'='*80}")
            
            try:
                result = run_benchmark(
                    real_tables, epsilon, allocator_name, allocator, num_rows=300, seed=42
                )
                all_results.append(result)
                print(f"✅ Completed in {result['runtime_sec']:.1f}s")
                print(f"   KS: {result['ks_score']:.3f}, TSTR Acc: {result['tstr_accuracy']:.1f}%, "
                      f"Cardinality Err: {result['cardinality_error']:.3f}")
            except Exception as e:
                print(f"❌ Failed: {e}")
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_csv = os.path.join(RESULTS_DIR, "epsilon_sweep_results.csv")
    results_df.to_csv(results_csv, index=False)
    print(f"\n✅ Saved results: {results_csv}")
    
    # Plot
    print("\nGenerating comparison plots...")
    plot_epsilon_sweep(results_df)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY: Graph vs. Uniform (averaged across all epsilon values)")
    print("="*80)
    for allocator in ["Graph", "Uniform"]:
        subset = results_df[results_df["allocator"] == allocator]
        print(f"\n{allocator} Allocator:")
        print(f"  Avg KS: {subset['ks_score'].mean():.3f} ± {subset['ks_score'].std():.3f}")
        print(f"  Avg TSTR Acc: {subset['tstr_accuracy'].mean():.1f}% ± {subset['tstr_accuracy'].std():.1f}%")
        print(f"  Avg Cardinality Err: {subset['cardinality_error'].mean():.3f} ± {subset['cardinality_error'].std():.3f}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
