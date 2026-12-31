"""
Author: Huy Le (hl9082)

This is step 1 of the milestone.
Validate refined complexes and add Delta G values to the train/test indexes.

"""

import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple


PK_TO_KCAL_MOL = -1.364
EXPECTED_COMPLEX_COUNT = 1300
PDB_ID_PATTERN = re.compile(r"[a-z0-9]{4}")
REQUIRED_COLUMNS = {"pdb_id", "neg_log_kd_ki"}


def read_index(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Read an index CSV and reject missing labels and duplicate PDB IDs.
    
    
    
    Args:
        path: Path to the index CSV file.

    Returns:
        A tuple containing the list of fieldnames and the list of valid rows.

    Raises:
        ValueError: If the CSV is malformed, missing required columns, or contains invalid data.
    """
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Index CSV has no header: {path}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Index CSV has duplicate column names: {path}")
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Missing required columns in {path}: {sorted(missing_columns)}"
            )

        rows = []
        seen_ids = set()
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed CSV row at {path}:{line_number}")

            pdb_id = (row["pdb_id"] or "").strip().lower()
            if not PDB_ID_PATTERN.fullmatch(pdb_id):
                raise ValueError(
                    f"Invalid or missing PDB ID at {path}:{line_number}: "
                    f"{row['pdb_id']!r}"
                )
            if pdb_id in seen_ids:
                raise ValueError(
                    f"Duplicate PDB ID {pdb_id!r} at {path}:{line_number}"
                )
            seen_ids.add(pdb_id)

            raw_label = (row["neg_log_kd_ki"] or "").strip()
            if not raw_label:
                raise ValueError(
                    f"Missing neg_log_kd_ki label for {pdb_id} at "
                    f"{path}:{line_number}"
                )
            try:
                label = float(raw_label)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid neg_log_kd_ki label for {pdb_id} at "
                    f"{path}:{line_number}: {raw_label!r}"
                ) from exc
            if not math.isfinite(label):
                raise ValueError(
                    f"Non-finite neg_log_kd_ki label for {pdb_id} at "
                    f"{path}:{line_number}: {raw_label!r}"
                )

            rows.append(row)

    return reader.fieldnames, rows


def validate_refined_complexes(
    refined_dir: Path, indexes: Dict[Path, List[Dict[str, str]]]
) -> None:
    """
    Validate IDs, labels, and required files for every refined complex.
    Args:
        refined_dir: Path to the directory containing refined complexes.
        indexes: Dictionary mapping index CSV paths to their parsed rows.

    Raises:
        FileNotFoundError: If the refined directory or required structure files are missing.
        ValueError: If there are duplicate PDB IDs, missing labels, or other inconsistencies.
    
    
    """
    if not refined_dir.is_dir():
        raise FileNotFoundError(f"Refined directory not found: {refined_dir}")

    known_ids = {}
    for path, rows in indexes.items():
        for line_number, row in enumerate(rows, start=2):
            pdb_id = row["pdb_id"].strip().lower()
            if pdb_id in known_ids:
                previous_path, previous_line = known_ids[pdb_id]
                raise ValueError(
                    f"Duplicate PDB ID {pdb_id!r} in {path}:{line_number}; "
                    f"already present at {previous_path}:{previous_line}"
                )
            known_ids[pdb_id] = (path, line_number)

    refined_dirs = {}
    for complex_dir in refined_dir.iterdir():
        if not complex_dir.is_dir():
            continue
        pdb_id = complex_dir.name.lower()
        if not PDB_ID_PATTERN.fullmatch(pdb_id):
            raise ValueError(f"Invalid refined complex directory: {complex_dir}")
        if pdb_id in refined_dirs:
            raise ValueError(
                f"Duplicate refined PDB ID {pdb_id!r}: "
                f"{refined_dirs[pdb_id]} and {complex_dir}"
            )
        refined_dirs[pdb_id] = complex_dir

    if len(refined_dirs) != EXPECTED_COMPLEX_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COMPLEX_COUNT} refined complexes, "
            f"found {len(refined_dirs)}"
        )

    missing_labels = sorted(set(refined_dirs) - set(known_ids))
    if missing_labels:
        raise ValueError(
            "Missing neg_log_kd_ki labels for refined PDB IDs: "
            + ", ".join(missing_labels)
        )

    index_ids_without_directories = sorted(set(known_ids) - set(refined_dirs))
    if index_ids_without_directories:
        raise ValueError(
            "Index PDB IDs missing from refined/: "
            + ", ".join(index_ids_without_directories)
        )

    for pdb_id, complex_dir in refined_dirs.items():
        required_files = (
            complex_dir / f"{pdb_id}_protein.pdb",
            complex_dir / f"{pdb_id}_ligand.mol2",
        )
        for required_file in required_files:
            if not required_file.is_file() or required_file.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Missing or empty required structure file: {required_file}"
                )


def add_delta_g(fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    """
    
    Add Delta G values in place using the neg_log_kd_ki label.

    Args:
        fieldnames: List of CSV field names, which will be updated to include "delta_g" if not already present.
        rows: List of dictionaries representing CSV rows, which will be updated in place with the calculated Delta G values.
    """

    for row in rows:
        label = float(row["neg_log_kd_ki"])
        row["delta_g"] = f"{PK_TO_KCAL_MOL * label:.4f}"
    if "delta_g" not in fieldnames:
        fieldnames.append("delta_g")


def write_index(
    path: Path, fieldnames: List[str], rows: List[Dict[str, str]]
) -> None:

    """
    
    Write the CSV index to the specified path.

    Args:
        path: Path to the output CSV file.
        fieldnames: List of CSV field names.
        rows: List of dictionaries representing CSV rows.
    
    
    """
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "data" / "2007"
    train_path = data_dir / "train_index.csv"
    test_path = data_dir / "test_index.csv"
    refined_dir = data_dir / "refined"

    train_fields, train_rows = read_index(train_path)
    test_fields, test_rows = read_index(test_path)
    validate_refined_complexes(
        refined_dir,
        {train_path: train_rows, test_path: test_rows},
    )

    add_delta_g(train_fields, train_rows)
    add_delta_g(test_fields, test_rows)
    write_index(train_path, train_fields, train_rows)
    write_index(test_path, test_fields, test_rows)


if __name__ == "__main__":
    main()
