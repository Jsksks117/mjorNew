from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from sdv.datasets.demo import download_demo, get_available_demos
from sdv.datasets.local import load_csvs

from modules.module1_schema_parser import parse_schema


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _resolve_dataset_name(dataset_hint: str, modality: str = "multi_table") -> str:
    available = get_available_demos(modality)
    if available.empty:
        raise ValueError(f"No {modality} demo datasets were found.")

    names = available["dataset_name"].astype(str).tolist()
    normalized_names = {_normalize(name): name for name in names}

    normalized_hint = _normalize(dataset_hint)
    if normalized_hint in normalized_names:
        return normalized_names[normalized_hint]

    hint_tokens = [token for token in re.split(r"[^a-z0-9]+", dataset_hint.lower()) if token]
    scored_matches: list[tuple[int, int, str]] = []
    for name in names:
        normalized_name = _normalize(name)
        score = sum(1 for token in hint_tokens if token in normalized_name)
        if score:
            scored_matches.append((score, len(normalized_name), name))

    if scored_matches:
        scored_matches.sort(reverse=True)
        return scored_matches[0][2]

    close_matches = [name for name in names if any(token in _normalize(name) for token in hint_tokens)]
    raise ValueError(
        f"Could not resolve dataset hint '{dataset_hint}'. Available multi-table demos include: "
        f"{', '.join(names[:20])}. Close matches: {', '.join(close_matches[:10]) or 'none'}"
    )


def _copy_csvs(source_dir: Path, target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied_files: list[Path] = []

    for csv_path in sorted(source_dir.glob("*.csv")):
        destination = target_dir / csv_path.name
        shutil.copy2(csv_path, destination)
        copied_files.append(destination)

    if not copied_files:
        raise FileNotFoundError(f"No CSV files were found in {source_dir}")

    return copied_files


def _print_schema_summary(schema_info: dict[str, object]) -> None:
    print("\nDetected primary keys:")
    for table_name, primary_key in schema_info["primary_keys"].items():
        print(f"  - {table_name}: {primary_key}")

    print("\nDetected relationships:")
    relationships = schema_info["relationships"]
    if not relationships:
        print("  (none detected)")
        return

    for parent, parent_pk, child, child_fk in relationships:
        print(f"  - {parent}.{parent_pk} -> {child}.{child_fk}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download a smaller SDV relational demo dataset and export clean CSVs."
    )
    parser.add_argument(
        "--dataset",
        default="rossmann",
        help=(
            "Dataset name or keyword hint. Examples: 'rossmann', 'Texas Hospital', "
            "'Rossmann Store'."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="demo_dataset_exports",
        help="Directory where the downloaded demo and clean CSVs will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output folders before writing new files.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available multi-table demo datasets and exit.",
    )
    args = parser.parse_args()

    if args.list:
        demos = get_available_demos("multi_table")
        if demos.empty:
            print("No multi-table demos were found.")
            return 0

        print(demos.to_string(index=False))
        return 0

    output_root = Path(args.output_dir).resolve()
    download_dir = output_root / "downloaded"
    csv_dir = output_root / "csvs"

    if args.overwrite:
        shutil.rmtree(output_root, ignore_errors=True)
    elif output_root.exists():
        raise FileExistsError(
            f"Output directory '{output_root}' already exists. Use --overwrite to replace it."
        )

    resolved_dataset = _resolve_dataset_name(args.dataset, modality="multi_table")
    print(f"Resolved dataset: {resolved_dataset}")

    print(f"Downloading '{resolved_dataset}' to {download_dir}...")
    download_demo(
        modality="multi_table",
        dataset_name=resolved_dataset,
        output_folder_name=str(download_dir),
    )

    data_folder = download_dir / "data"
    loaded_tables = load_csvs(str(data_folder))
    copied_csvs = _copy_csvs(data_folder, csv_dir)

    print("\nCopied CSV files:")
    for copied_file in copied_csvs:
        print(f"  - {copied_file}")

    schema_info = parse_schema(loaded_tables)
    _print_schema_summary(schema_info)

    summary = {
        "dataset": resolved_dataset,
        "source_data_folder": str(data_folder),
        "csv_output_folder": str(csv_dir),
        "tables": list(loaded_tables.keys()),
        "primary_keys": schema_info["primary_keys"],
        "relationships": schema_info["relationships"],
    }

    summary_path = output_root / "schema_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nWrote summary to {summary_path}")
    print(
        "\nNext step: point module1_schema_parser.py at the clean CSV folder, "
        f"for example: {csv_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())