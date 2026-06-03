# Graph-Coordinated Differentially Private Multi-Relational Data Synthesis

This project is a proof of concept for generating synthetic multi-table relational datasets under differential privacy. It combines schema inference, privacy-budget allocation on a dependency graph, table-by-table DP synthesis, relational reconstruction, serialization, and evaluation.

The implementation is organized as a modular pipeline and is designed to work with:

- uploaded CSV tables through a Streamlit UI
- prepared demo relational datasets
- benchmark scripts for quality and privacy evaluation
- optional dataset adapters such as the Berka financial dataset loader

## What this project does

Given two or more related tables, the pipeline:

1. infers primary keys and foreign-key-like relationships
2. builds a directed acyclic graph of table dependencies
3. allocates a global privacy budget across tables
4. trains a DP-CTGAN model per table
5. reconstructs foreign-key links in the synthetic output
6. exports the synthetic tables as CSV or ZIP
7. evaluates fidelity, relational integrity, utility, and privacy

## Core idea

The project treats the relational schema as a graph.

- parent tables are generated before child tables
- tables with more downstream impact receive more budget
- a priority table can be boosted when downstream utility matters more, such as for TSTR evaluation

This gives the system a graph-coordinated approach to differential privacy rather than a flat per-table split.

## Main components

### 1. Schema parsing

File: modules/module1_schema_parser.py

This module inspects the input tables and infers:

- primary keys
- candidate foreign-key relationships
- a DAG-based generation order
- a schema definition mapping each table to its parent tables

### 2. Privacy allocation

File: modules/module2_privacy_allocator.py

This module wraps the graph-based allocator in schema_budget_allocator.py and distributes the global epsilon budget across tables using downstream fan-out and optional priority weighting.

### 3. Synthetic data generation

File: modules/module3_synthesis_engine.py

This is the main synthesis engine. It:

- builds column encodings for DP-CTGAN
- trains a differentially private model per table
- adapts training settings based on the assigned epsilon
- generates synthetic rows
- decodes tensors back into pandas DataFrames
- restores foreign keys after per-table generation

### 4. Output serialization

File: modules/module4_output_serializer.py

This module exports synthetic tables as a ZIP archive of CSV files.

### 5. Evaluation

File: modules/module5_evaluation_engine.py

This module evaluates synthetic quality using:

- marginal fidelity metrics
- relational integrity checks
- Train-on-Synthetic, Test-on-Real evaluation
- a privacy-oriented audit based on nearest-neighbor distances and a baseline membership inference style check

## User-facing app

File: app.py

The Streamlit app provides an interactive interface to:

- upload relational CSV tables
- set the global privacy budget
- choose the number of rows to generate
- run the full PoC pipeline
- inspect inferred schema, budget allocation, synthetic output, and evaluation results

## Benchmark and research scripts

The repository also includes scripts for repeatable experiments:

- scripts/run_full_priority_benchmark.py — runs epsilon sweeps and compares allocators
- scripts/run_single_priority.py — single-run benchmark for a chosen configuration
- scripts/diagnostic_priority_alloc.py — helper for inspecting allocation behavior
- modules/repro_benchmark.py — reusable benchmarking entry point
- research_benchmark_master.py — broader benchmark driver
- research_mia_validation.py — membership inference validation workflow
- research_duckdb_scalability.py — scalability experiments around evaluation

## Dataset preparation

### Demo dataset preparation

File: prepare_relational_demo_dataset.py

This script downloads or copies an SDV demo relational dataset, normalizes it, parses the schema, and writes a schema summary JSON file.

### Artificial relational benchmark dataset

File: generate_artificial_relational_dataset.py

This script creates a six-table synthetic benchmark dataset under a fixed schema for testing and evaluation.

### Berka dataset adapter

File: berka_adapter.py

This loader is intended to map the Czech Bank Berka dataset into the project’s synthesis format. It is useful for high-sensitivity financial relational data.

## Repository structure

- app.py — Streamlit PoC interface
- dp_ctgan.py — DP-CTGAN training utilities and privacy accounting
- dp_evaluator.py — quality, relational, utility, and privacy metrics
- schema_budget_allocator.py — graph-based epsilon allocation
- multi_relational_pipeline.py — earlier orchestration prototype
- modules/ — modular implementation used by the app and benchmarks
- data/ — bundled example datasets and schema summaries
- research_results/ — benchmark outputs
- scripts/ — benchmark and diagnostic entry points

## Dependencies

The project uses the following major packages:

- pandas
- numpy
- torch
- sdv
- opacus
- dp-accounting
- networkx
- duckdb
- scikit-learn
- scipy
- streamlit
- matplotlib
- seaborn
- sqlalchemy

## Installation

Create a Python environment and install the required packages.

Typical setup:

1. Create and activate a virtual environment
2. Install the packages listed above
3. Run the app or one of the benchmark scripts

If you are using the SDV stack, make sure compatible versions of torch, opacus, and sdv are installed together.

## Running the Streamlit app

Launch the UI from the project root and upload at least two CSV files representing related tables.

In the app you can:

- select the privacy budget
- choose output row counts
- run the schema parser
- allocate privacy on the DAG
- synthesize tables
- export and evaluate results

## Running the benchmark scripts

The scripts in scripts/ are intended for reproducible experiments over the bundled datasets. They compare privacy allocators, runtime, fidelity, and downstream task performance.

## Evaluation metrics

The project reports the following metrics:

- average KS score for continuous features
- Jensen-Shannon divergence for categorical features
- foreign-key violation rate
- cardinality ratio error
- TSTR accuracy and AUC
- privacy audit statistics such as distance-to-closest-record

## Example workflow

1. Prepare or upload a relational dataset
2. Parse the schema and infer table dependencies
3. Allocate epsilon across the schema graph
4. Train a DP-CTGAN per table
5. Rebuild foreign-key links in the synthetic data
6. Evaluate fidelity and privacy
7. Export the final synthetic tables

## Notes

- The project is a proof of concept and is optimized for clarity and experimentation rather than production deployment.
- Some scripts and adapters are exploratory and may require local path adjustment depending on your dataset layout.
- The schema parser uses heuristics, so relationship inference may need review on unfamiliar datasets.

## Suggested next steps

- replace heuristic schema inference with explicit metadata when available
- improve categorical handling and joint relational consistency
- add automated tests for allocator and evaluator behavior
- document dataset-specific adapters and benchmark configurations

## License

No license file is included in the repository. Add one if you intend to distribute or publish the project.