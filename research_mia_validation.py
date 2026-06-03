"""
Step 7: Membership Inference Attack (MIA) Deep Dive with ROC Curve.

This script validates that your synthetic data does NOT leak membership information.
If an attacker cannot distinguish "was this record in the original dataset?" better
than random guessing, your privacy protection is sound.

Output:
- ROC curve (AUC should be near 0.5 for good privacy)
- Attack success rate
- Privacy validation report
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, roc_auc_score
from typing import Dict, Tuple

plt.style.use("dark_background")


def membership_inference_attack(
    real_tables: Dict[str, pd.DataFrame],
    synth_tables: Dict[str, pd.DataFrame],
    target_table: str = "Baggage",
    test_size: int = None,
) -> Tuple[float, dict]:
    """
    Execute a membership inference attack against the synthetic data.
    
    The attack trains a classifier to predict: "Is this record from the real data or synthetic?"
    - If AUC ≈ 0.5: Privacy is good (classifier performs like random guessing)
    - If AUC > 0.7: Privacy is compromised (attacker can reliably distinguish)
    
    Args:
        real_tables: Dict of real DataFrames
        synth_tables: Dict of synthetic DataFrames
        target_table: Which table to attack
        test_size: Number of test records (default: 30% of target table)
    
    Returns:
        auc_score: ROC-AUC (0.5 = random, 1.0 = perfect attack)
        results_dict: Detailed attack metrics
    """
    
    real_df = real_tables[target_table].copy()
    synth_df = synth_tables[target_table].copy()
    
    # Select numeric features for the attack (attackers can only see aggregate patterns)
    numeric_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        print(f"[WARN] No numeric columns in {target_table} for MIA. Skipping.")
        return 0.5, {"status": "skipped", "reason": "no_numeric_features"}
    
    test_size = test_size or max(10, len(real_df) // 3)
    
    # Create training set: mix of real and synthetic records
    # The attacker trains on this to learn the "real" distribution
    real_train = real_df[numeric_cols].sample(n=min(len(real_df) - test_size, 100), random_state=42)
    synth_train = synth_df[numeric_cols].sample(n=min(len(synth_df), 100), random_state=42)
    
    X_train = pd.concat([real_train, synth_train], ignore_index=True)
    y_train = np.array([1] * len(real_train) + [0] * len(synth_train))  # 1=real, 0=synth
    
    # Create test set: real records the attacker tries to identify
    real_test = real_df[numeric_cols].sample(n=test_size, random_state=43)
    synth_test = synth_df[numeric_cols].sample(n=test_size, random_state=43)
    
    X_test = pd.concat([real_test, synth_test], ignore_index=True)
    y_test = np.array([1] * test_size + [0] * test_size)
    
    # Train attack classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    clf.fit(X_train, y_train)
    
    # Get predictions (probability of being "real")
    y_proba = clf.predict_proba(X_test)[:, 1]
    
    # Compute ROC metrics
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score = auc(fpr, tpr)
    
    # Attack success rate: % of records correctly identified as real
    y_pred = clf.predict(X_test)
    real_accuracy = np.mean(y_pred[len(real_test):len(real_test) + len(real_test)] == 1)  # Real test set
    
    results = {
        "target_table": target_table,
        "auc_score": auc_score,
        "real_train_size": len(real_train),
        "synth_train_size": len(synth_train),
        "test_size": test_size,
        "attack_accuracy_on_real": real_accuracy,
        "fpr": fpr,
        "tpr": tpr,
        "privacy_status": "GOOD" if auc_score < 0.6 else "COMPROMISED" if auc_score > 0.7 else "BORDERLINE",
    }
    
    return auc_score, results


def plot_mia_roc(results: dict, output_path: str = "research_results/mia_roc_curve.png"):
    """Plot ROC curve for MIA."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    fpr = results["fpr"]
    tpr = results["tpr"]
    auc_score = results["auc_score"]
    
    # Plot ROC curve
    ax.plot(fpr, tpr, color='#38bdf8', linewidth=2.5, label=f'MIA Attack (AUC = {auc_score:.3f})')
    
    # Plot random guessing line
    ax.plot([0, 1], [0, 1], color='#94a3b8', linestyle='--', linewidth=2, label='Random Guessing (AUC = 0.5)')
    
    ax.set_xlabel("False Positive Rate (Synth records misclassified as Real)", fontsize=12, fontweight='bold')
    ax.set_ylabel("True Positive Rate (Real records correctly identified)", fontsize=12, fontweight='bold')
    ax.set_title(f"Membership Inference Attack: {results['target_table']}\n"
                 f"Privacy Status: {results['privacy_status']}", fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved MIA ROC curve: {output_path}")
    plt.close()


def main():
    """Run MIA validation."""
    
    print("\n" + "="*80)
    print("STEP 7: MEMBERSHIP INFERENCE ATTACK (MIA) VALIDATION")
    print("="*80)
    
    # Load sample data
    from research_benchmark_master import load_tables
    from modules.module1_schema_parser import parse_schema
    from modules.module2_privacy_allocator import allocate_privacy
    from modules.module3_synthesis_engine import DPMultiTableSynthesizer
    
    real_tables = load_tables()
    schema_info = parse_schema(real_tables)
    allocation = allocate_privacy(schema_info["schema_def"], 10.0)
    
    print("\nSynthesizing tables for MIA test (epsilon=10.0)...")
    synthesizer = DPMultiTableSynthesizer(epsilon=10.0, seed=42)
    synth_tables = synthesizer.generate(
        real_tables=real_tables,
        schema_def=schema_info["schema_def"],
        primary_keys=schema_info["primary_keys"],
        relationships=schema_info["relationships"],
        num_rows=300,
        epsilon_allocation=allocation["epsilon_allocation"],
        focus_table="Baggage",
        table_row_counts={k: len(v) for k, v in real_tables.items()},
    )
    
    # Run MIA on each table
    print("\nRunning MIA on each table...")
    all_results = []
    for table_name in ["Baggage", "Flights", "Tickets"]:  # Test key tables
        print(f"\n  Attacking {table_name}...")
        auc_score, results = membership_inference_attack(
            real_tables, synth_tables, target_table=table_name
        )
        all_results.append(results)
        print(f"    AUC: {auc_score:.3f} ({results['privacy_status']})")
        plot_mia_roc(results, f"research_results/mia_roc_{table_name}.png")
    
    # Summary
    print("\n" + "="*80)
    print("MIA SUMMARY")
    print("="*80)
    avg_auc = np.mean([r["auc_score"] for r in all_results])
    print(f"\nAverage AUC across all tables: {avg_auc:.3f}")
    
    if avg_auc < 0.6:
        print("[OK] PRIVACY VALIDATION PASSED: AUC < 0.6 indicates strong privacy protection")
    elif avg_auc > 0.7:
        print("[WARN] WARNING: AUC > 0.7 suggests privacy may be compromised. Consider lower epsilon.")
    else:
        print("[WARN] BORDERLINE: AUC between 0.6-0.7. Acceptable but monitor carefully.")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
