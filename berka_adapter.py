"""
Step 4: Berka Dataset Adapter.

Transitions from TP-Link aviation dataset to Czech Bank Berka dataset.
Maps Berka table structure (accounts, loans, transactions, etc.) to our schema.

**NOT YET COMPLETE** - Run after epsilon sweep benchmark validates system.

Usage (after dataset download):
    python berka_adapter.py --dataset-path /path/to/berka/data

Dataset Info:
    - Source: UCI ML Repository (Czech Bank Dataset)
    - Tables: 8 (Accounts, Clients, Dispositions, Transactions, Loans, etc.)
    - Rows: ~500K transactions
    - Relations: Complex multi-way joins (account→client, loan→account, etc.)
    - Privacy Sensitivity: HIGH (financial data, transaction history)

Schema Mapping:
    Berka Table          | Our Schema         | Key Columns
    ─────────────────────┼────────────────────┼───────────────────────────
    Accounts             | Base entity        | account_id, district_id
    Clients              | Entities           | client_id, birth_date
    Dispositions         | Relationships      | disp_id, client_id, account_id
    Loans                | Hierarchical data  | loan_id, account_id
    Transactions         | Time series        | trans_id, account_id, amount
    Cards                | Extensions         | card_id, disp_id
    Demographic         | Attributes         | district_id, region
    Orders (optional)   | Additional         | order_id, account_id
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import argparse


class BerkaDatasetLoader:
    """Loads and maps Berka dataset to our synthesis framework."""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.tables = {}
        
    def load_raw_berka_files(self) -> Dict[str, pd.DataFrame]:
        """
        Load raw Berka CSV files from UCI repository format.
        
        File format expected:
            - account.txt (semicolon-delimited)
            - client.txt
            - disp.txt (dispositions)
            - trans.txt (transactions)
            - loan.txt
            - card.txt
            - district.txt
        
        Returns:
            Dict of raw DataFrames
        """
        print(f"📂 Loading Berka dataset from {self.dataset_path}...")
        
        # Map file patterns to table names
        file_mappings = {
            "account": "Accounts",
            "client": "Clients",
            "disp": "Dispositions",
            "trans": "Transactions",
            "loan": "Loans",
            "card": "Cards",
            "district": "Districts",
        }
        
        for file_pattern, table_name in file_mappings.items():
            # Search for file (handle various extensions)
            file_path = self.dataset_path / f"{file_pattern}.txt"
            if not file_path.exists():
                print(f"  ⚠️  Missing: {file_path} (optional)")
                continue
            
            # Load with semicolon delimiter
            df = pd.read_csv(file_path, sep=";", encoding="latin-1")
            self.tables[table_name] = df
            print(f"  ✅ {table_name}: {len(df):,} rows, {len(df.columns)} cols")
        
        return self.tables
    
    def clean_and_normalize(self) -> Dict[str, pd.DataFrame]:
        """
        Clean Berka tables:
        - Remove/normalize problematic columns
        - Handle missing values
        - Normalize date/currency columns
        - Create referential integrity constraints
        """
        print("\n🧹 Cleaning and normalizing Berka data...")
        
        cleaned = {}
        
        # Accounts: Keep account_id, district_id, frequency
        if "Accounts" in self.tables:
            df = self.tables["Accounts"].copy()
            df.columns = df.columns.str.lower().str.strip()
            # Keep only numeric/categorical columns
            df = df[["account_id", "district_id", "frequency"]].fillna(0)
            cleaned["Accounts"] = df
            print(f"  ✅ Accounts: {len(df)} rows")
        
        # Clients: Keep client_id, district_id, birth_date, gender
        if "Clients" in self.tables:
            df = self.tables["Clients"].copy()
            df.columns = df.columns.str.lower().str.strip()
            df = df[["client_id", "district_id", "birth_date", "gender"]].fillna(0)
            cleaned["Clients"] = df
            print(f"  ✅ Clients: {len(df)} rows")
        
        # Dispositions: client_id, account_id, type
        if "Dispositions" in self.tables:
            df = self.tables["Dispositions"].copy()
            df.columns = df.columns.str.lower().str.strip()
            df = df[["disp_id", "client_id", "account_id", "type"]].fillna(0)
            cleaned["Dispositions"] = df
            print(f"  ✅ Dispositions: {len(df)} rows")
        
        # Transactions: account_id, amount, operation, balance
        if "Transactions" in self.tables:
            df = self.tables["Transactions"].copy()
            df.columns = df.columns.str.lower().str.strip()
            # Ensure amount/balance are numeric
            df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0)
            df["balance"] = pd.to_numeric(df.get("balance", 0), errors="coerce").fillna(0)
            df = df[["trans_id", "account_id", "amount", "balance", "operation"]].fillna(0)
            cleaned["Transactions"] = df
            print(f"  ✅ Transactions: {len(df)} rows")
        
        # Loans: account_id, amount, duration, status
        if "Loans" in self.tables:
            df = self.tables["Loans"].copy()
            df.columns = df.columns.str.lower().str.strip()
            df = df[["loan_id", "account_id", "amount", "duration", "status"]].fillna(0)
            cleaned["Loans"] = df
            print(f"  ✅ Loans: {len(df)} rows")
        
        # Cards: disp_id, type, issued_date
        if "Cards" in self.tables:
            df = self.tables["Cards"].copy()
            df.columns = df.columns.str.lower().str.strip()
            df = df[["card_id", "disp_id", "type", "issued_date"]].fillna(0)
            cleaned["Cards"] = df
            print(f"  ✅ Cards: {len(df)} rows")
        
        return cleaned
    
    def create_synthesis_input(self, cleaned_tables: Dict) -> Dict[str, pd.DataFrame]:
        """
        Transform cleaned Berka tables into synthesis input format.
        
        Maps Berka relationships to our DP synthesis schema:
        - Primary keys become entity IDs
        - Foreign keys create relationships
        - Numeric columns preserved for synthesis
        - Categorical columns encoded
        """
        print("\n🔄 Creating synthesis input format...")
        
        synthesis_input = {}
        
        # Example: Districts (base entity, no FKs)
        if "Districts" in cleaned_tables:
            df = cleaned_tables["Districts"].copy()
            # Normalize numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-8)
            synthesis_input["Districts"] = df
            print(f"  ✅ Districts: {len(df)} rows (base entity)")
        
        # Example: Accounts (FK to Districts)
        if "Accounts" in cleaned_tables:
            df = cleaned_tables["Accounts"].copy()
            synthesis_input["Accounts"] = df
            print(f"  ✅ Accounts: {len(df)} rows (FK: district_id → Districts)")
        
        # Example: Transactions (FK to Accounts)
        if "Transactions" in cleaned_tables:
            df = cleaned_tables["Transactions"].copy()
            synthesis_input["Transactions"] = df
            print(f"  ✅ Transactions: {len(df)} rows (FK: account_id → Accounts)")
        
        return synthesis_input
    
    def validate_referential_integrity(self, tables: Dict) -> None:
        """Check foreign key relationships."""
        print("\n🔗 Validating referential integrity...")
        
        # Example: Accounts.district_id → Districts.district_id
        if "Accounts" in tables and "Districts" in tables:
            acc_dist_ids = set(tables["Accounts"]["district_id"].unique())
            dist_ids = set(tables["Districts"]["district_id"].unique())
            orphaned = len(acc_dist_ids - dist_ids)
            if orphaned > 0:
                print(f"  ⚠️  Accounts: {orphaned} orphaned district references")
            else:
                print(f"  ✅ Accounts → Districts: OK")
        
        # Example: Transactions.account_id → Accounts.account_id
        if "Transactions" in tables and "Accounts" in tables:
            trans_acc_ids = set(tables["Transactions"]["account_id"].unique())
            acc_ids = set(tables["Accounts"]["account_id"].unique())
            orphaned = len(trans_acc_ids - acc_ids)
            if orphaned > 0:
                print(f"  ⚠️  Transactions: {orphaned} orphaned account references")
            else:
                print(f"  ✅ Transactions → Accounts: OK")
    
    def process(self) -> Dict[str, pd.DataFrame]:
        """Full pipeline: load → clean → validate → format."""
        print("="*80)
        print("BERKA DATASET PROCESSING PIPELINE")
        print("="*80)
        
        # Step 1: Load
        self.load_raw_berka_files()
        
        # Step 2: Clean
        cleaned = self.clean_and_normalize()
        
        # Step 3: Validate
        self.validate_referential_integrity(cleaned)
        
        # Step 4: Format for synthesis
        synthesis_input = self.create_synthesis_input(cleaned)
        
        print("\n" + "="*80)
        print("✅ BERKA DATASET READY FOR SYNTHESIS")
        print("="*80)
        return synthesis_input


def main():
    parser = argparse.ArgumentParser(description="Load and process Berka dataset")
    parser.add_argument("--dataset-path", type=str, required=True,
                       help="Path to Berka dataset directory")
    args = parser.parse_args()
    
    loader = BerkaDatasetLoader(args.dataset_path)
    tables = loader.process()
    
    print(f"\n📊 Summary:")
    for table_name, df in tables.items():
        print(f"  {table_name}: {len(df):,} rows")
    
    # TODO: Pass tables to synthesis pipeline
    # from modules.module3_synthesis_engine import synthesize_all
    # results = synthesize_all(tables, global_epsilon=10.0, seed=42)


if __name__ == "__main__":
    main()
