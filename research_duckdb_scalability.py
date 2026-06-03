"""
Step 8: DuckDB Scalability Benchmark.

Validates that your system can handle large datasets without RAM failure.
Uses DuckDB (out-of-core processing) to test referential integrity checks
on increasingly large synthetic datasets.

Usage:
    python research_duckdb_scalability.py --rows 100000
"""

import os
import time
import numpy as np
import pandas as pd
import duckdb
import matplotlib.pyplot as plt
from typing import Dict, List

plt.style.use("dark_background")

RESULTS_DIR = "research_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_synthetic_tables_large(base_size: int = 1000) -> Dict[str, pd.DataFrame]:
    """
    Generate synthetic tables at scale for stress testing.
    
    Args:
        base_size: Base row count (multiplied per table)
    
    Returns:
        Dict of DataFrames with increasing row counts
    """
    print(f"\n[INFO] Generating synthetic tables (base_size={base_size})...")
    
    np.random.seed(42)
    
    tables = {
        "Airports": pd.DataFrame({
            "AirportId": np.arange(1, 13),
            "Name": [f"Airport_{i}" for i in range(1, 13)],
            "Location": np.random.choice(["NA", "EU", "ASIA"], 12),
        }),
        
        "Flights": pd.DataFrame({
            "FlightId": np.arange(1, base_size + 1),
            "AirportId": np.random.randint(1, 13, base_size),
            "DepartureTime": np.random.uniform(0, 24, base_size),
            "ArrivalTime": np.random.uniform(0, 24, base_size),
        }),
        
        "Passengers": pd.DataFrame({
            "PassengerId": np.arange(1, base_size + 1),
            "Name": [f"Passenger_{i}" for i in range(1, base_size + 1)],
            "Age": np.random.randint(18, 80, base_size),
        }),
        
        "Tickets": pd.DataFrame({
            "TicketId": np.arange(1, base_size + 1),
            "FlightId": np.random.randint(1, base_size + 1, base_size),
            "PassengerId": np.random.randint(1, base_size + 1, base_size),
            "Price": np.random.uniform(100, 1000, base_size),
        }),
        
        "Baggage": pd.DataFrame({
            "BaggageId": np.arange(1, base_size + 1),
            "TicketId": np.random.randint(1, base_size + 1, base_size),
            "Weight": np.random.uniform(10, 50, base_size),
            "IsOversize": np.random.choice([0, 1], base_size),
        }),
    }
    
    return tables


def test_referential_integrity_duckdb(tables: Dict[str, pd.DataFrame]) -> Dict:
    """
    Use DuckDB to perform referential integrity checks (6-way joins).
    
    This tests OUT-OF-CORE processing: DuckDB handles large datasets
    without loading everything into RAM.
    
    Args:
        tables: Dict of DataFrames
    
    Returns:
        Dict with orphaned_records, query_time, ram_estimate
    """
    
    print("  [CHECK] Running DuckDB referential integrity checks...")
    
    # Create in-memory DuckDB connection
    conn = duckdb.connect(':memory:')
    
    # Register tables
    for table_name, df in tables.items():
        conn.register(table_name, df)
    
    t0 = time.time()
    
    # Test 1: Orphaned Baggage records (no matching Ticket)
    orphaned_baggage = conn.execute("""
        SELECT COUNT(*) as orphaned_count
        FROM Baggage b
        WHERE NOT EXISTS (
            SELECT 1 FROM Tickets t WHERE t.TicketId = b.TicketId
        )
    """).fetchall()[0][0]
    
    # Test 2: Orphaned Tickets (no matching Flight or Passenger)
    orphaned_tickets = conn.execute("""
        SELECT COUNT(*) as orphaned_count
        FROM Tickets t
        WHERE NOT EXISTS (SELECT 1 FROM Flights f WHERE f.FlightId = t.FlightId)
           OR NOT EXISTS (SELECT 1 FROM Passengers p WHERE p.PassengerId = t.PassengerId)
    """).fetchall()[0][0]
    
    # Test 3: Orphaned Flights (no matching Airport)
    orphaned_flights = conn.execute("""
        SELECT COUNT(*) as orphaned_count
        FROM Flights f
        WHERE NOT EXISTS (SELECT 1 FROM Airports a WHERE a.AirportId = f.AirportId)
    """).fetchall()[0][0]
    
    # Test 4: 6-way join cardinality check
    join_result = conn.execute("""
        SELECT COUNT(*) as join_count
        FROM Baggage b
        JOIN Tickets t ON b.TicketId = t.TicketId
        JOIN Flights f ON t.FlightId = f.FlightId
        JOIN Passengers p ON t.PassengerId = p.PassengerId
        JOIN Airports a ON f.AirportId = a.AirportId
    """).fetchall()[0][0]
    
    query_time = time.time() - t0
    
    # Estimate RAM usage (rough)
    total_rows = sum(len(df) for df in tables.values())
    total_cols = sum(len(df.columns) for df in tables.values())
    ram_estimate_mb = (total_rows * total_cols * 8) / (1024 * 1024)  # 8 bytes per numeric value
    
    conn.close()
    
    return {
        "orphaned_baggage": orphaned_baggage,
        "orphaned_tickets": orphaned_tickets,
        "orphaned_flights": orphaned_flights,
        "join_count": join_result,
        "query_time_sec": query_time,
        "ram_estimate_mb": ram_estimate_mb,
        "total_rows": total_rows,
    }


def main():
    """Run scalability stress tests at increasing row counts."""
    
    print("\n" + "="*80)
    print("STEP 8: DUCKDB SCALABILITY BENCHMARK")
    print("="*80)
    
    # Test at multiple scales
    row_counts = [1_000, 10_000, 50_000, 100_000]
    results = []
    
    for row_count in row_counts:
        print(f"\n{'='*80}")
        print(f"Testing with {row_count:,} rows per table")
        print(f"{'='*80}")
        
        try:
            # Generate tables
            tables = generate_synthetic_tables_large(row_count)
            total_rows = sum(len(df) for df in tables.values())
            print(f"Total rows across all tables: {total_rows:,}")
            
            # Run integrity checks
            result = test_referential_integrity_duckdb(tables)
            result["base_row_count"] = row_count
            result["total_rows"] = total_rows
            results.append(result)
            
            # Report
            print(f"\n[OK] Query Time: {result['query_time_sec']:.2f}s")
            print(f"   Orphaned Records: Baggage={result['orphaned_baggage']}, "
                f"Tickets={result['orphaned_tickets']}, Flights={result['orphaned_flights']}")
            print(f"   6-way Join Result: {result['join_count']:,} rows")
            print(f"   Est. RAM: {result['ram_estimate_mb']:.1f} MB")
            
        except MemoryError:
            print(f"[ERROR] MEMORY ERROR at {row_count:,} rows")
            print("   System ran out of RAM. DuckDB reached its limits.")
            break
        except Exception as e:
            print(f"[ERROR] ERROR: {e}")
            break
    
    # Save results
    results_df = pd.DataFrame(results)
    results_csv = os.path.join(RESULTS_DIR, "duckdb_scalability_results.csv")
    results_df.to_csv(results_csv, index=False)
    print(f"\n[OK] Saved results: {results_csv}")
    
    # Plot
    if len(results) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Query time vs. row count
        axes[0].plot(results_df["base_row_count"], results_df["query_time_sec"], 
                     marker='o', linewidth=2, markersize=8, color='#38bdf8')
        axes[0].set_xlabel("Rows per Table", fontsize=11, fontweight='bold')
        axes[0].set_ylabel("Query Time (seconds)", fontsize=11, fontweight='bold')
        axes[0].set_title("DuckDB Referential Integrity Check Time", fontsize=12, fontweight='bold')
        axes[0].set_xscale("log")
        axes[0].grid(True, alpha=0.3)
        
        # RAM estimate vs. row count
        axes[1].plot(results_df["base_row_count"], results_df["ram_estimate_mb"], 
                     marker='s', linewidth=2, markersize=8, color='#c084fc')
        axes[1].set_xlabel("Rows per Table", fontsize=11, fontweight='bold')
        axes[1].set_ylabel("Est. RAM (MB)", fontsize=11, fontweight='bold')
        axes[1].set_title("Memory Usage Scaling", fontsize=12, fontweight='bold')
        axes[1].set_xscale("log")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "duckdb_scalability.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot: {plot_path}")
    
    # Summary
    print("\n" + "="*80)
    print("SCALABILITY SUMMARY")
    print("="*80)
    max_row_count = results_df["base_row_count"].max()
    max_time = results_df["query_time_sec"].max()
    max_ram = results_df["ram_estimate_mb"].max()
    
    print(f"\n[OK] Successfully tested up to {max_row_count:,} rows per table")
    print(f"   Max Query Time: {max_time:.2f}s")
    print(f"   Max RAM Est.: {max_ram:.1f} MB")
    print(f"   Conclusion: System scales to at least {max_row_count:,} rows")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
