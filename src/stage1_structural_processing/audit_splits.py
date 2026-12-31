"""Verify and partition the PDBbind v.2007 Refined and Core datasets.
This is the first step of stage 1.
This module validates the PDBbind v.2007 dataset partition prior to coordinate
processing. It verifies set cardinalities, parses experimental binding
affinities into standardized pK (-log10 Kd or Ki) and Gibbs free energy
(Delta G) values, checks for missing structural files or duplicate identifiers,
and exports clean train/test metadata manifests.
"""

from pathlib import Path
import re
from typing import Set, Tuple
import pandas as pd


# Thermodynamic conversion factor at 298.15 K: -RT * ln(10) in kcal/mol
PK_TO_KCAL_MOL: float = -1.364


def parse_core_list(core_file_path: Path) -> Set[str]:
    """Parses the CASF-2007 core set list file to extract PDB IDs.

    Args:
        core_file_path: Path to `INDEX_core_data.2007`, `core_195.lst`, or an
            equivalent core index file containing 4-character PDB identifiers.

    Returns:
        A set of lowercase 4-character PDB identifiers.

    Raises:
        FileNotFoundError: If `core_file_path` does not exist.
        ValueError: If malformed or duplicate PDB IDs are detected.
    """
    if not core_file_path.is_file():
        raise FileNotFoundError(f"Core list file not found: {core_file_path}")

    core_ids: Set[str] = set()
    with core_file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            # Extract the first whitespace-delimited token as the PDB ID
            pdb_id = line.split()[0].lower()
            if not re.fullmatch(r"[a-z0-9]{4}", pdb_id):
                raise ValueError(
                    f"Malformed PDB ID '{pdb_id}' at line {line_num} in "
                    f"{core_file_path}"
                )

            if pdb_id in core_ids:
                raise ValueError(
                    f"Duplicate PDB ID '{pdb_id}' found at line {line_num} in "
                    f"{core_file_path}"
                )
            core_ids.add(pdb_id)

    return core_ids


def parse_refined_index(index_file_path: Path) -> pd.DataFrame:
    """Parses PDBbind's `INDEX_refined_data.2007` file for affinities and metadata.

    Expected standard PDBbind index line format:
        `1a0q  2.00  1998  6.89  Kd=130nM      // 1a0q.pdf (ligand_name)`

    Args:
        index_file_path: Path to `INDEX_refined_data.2007`.

    Returns:
        A DataFrame indexed by `pdb_id` containing columns:
            - `resolution` (float): X-ray crystal resolution in Angstroms.
            - `release_year` (int): PDB release year.
            - `affinity_pk` (float): Standardized -log10(Kd or Ki) value.
            - `delta_g` (float): Estimated binding free energy in kcal/mol.
            - `raw_affinity` (str): Original affinity string (e.g., 'Kd=130nM').

    Raises:
        FileNotFoundError: If `index_file_path` does not exist.
        ValueError: If duplicate PDB IDs, unparseable rows, or missing/NaN
            affinity values are encountered.
    """
    if not index_file_path.is_file():
        raise FileNotFoundError(f"Refined index file not found: {index_file_path}")

    records = []
    seen_ids: Set[str] = set()

    with index_file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            # Strip trailing inline comments starting with '//'
            data_part = line.split("//")[0].strip()
            tokens = data_part.split()

            if len(tokens) < 5:
                raise ValueError(
                    f"Insufficient columns at line {line_num} in "
                    f"{index_file_path}: '{line}'"
                )

            pdb_id = tokens[0].lower()
            if not re.fullmatch(r"[a-z0-9]{4}", pdb_id):
                raise ValueError(
                    f"Invalid PDB ID '{pdb_id}' at line {line_num} in "
                    f"{index_file_path}"
                )

            if pdb_id in seen_ids:
                raise ValueError(
                    f"Duplicate PDB ID '{pdb_id}' at line {line_num} in "
                    f"{index_file_path}"
                )
            seen_ids.add(pdb_id)

            try:
                resolution = float(tokens[1])
                release_year = int(tokens[2])
                affinity_pk = float(tokens[3])
            except ValueError as exc:
                raise ValueError(
                    f"Numeric parsing error for '{pdb_id}' at line {line_num}: "
                    f"{exc}"
                ) from exc

            raw_affinity = tokens[4]
            delta_g = round(PK_TO_KCAL_MOL * affinity_pk, 4)

            records.append(
                {
                    "pdb_id": pdb_id,
                    "resolution": resolution,
                    "release_year": release_year,
                    "affinity_pk": affinity_pk,
                    "delta_g": delta_g,
                    "raw_affinity": raw_affinity,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid records parsed from {index_file_path}")

    # Fail fast on any missing or NaN labels
    if df[["pdb_id", "affinity_pk", "delta_g"]].isna().any().any():
        bad_rows = df[df[["pdb_id", "affinity_pk", "delta_g"]].isna().any(axis=1)]
        raise ValueError(f"Missing or NaN affinity labels detected:\n{bad_rows}")

    return df.set_index("pdb_id")


def verify_structural_files(
    pdb_ids: Set[str],
    structures_root: Path,
    protein_suffix: str = "_protein.pdb",
    ligand_suffix: str = "_ligand.mol2",
) -> None:
    """Verifies that every PDB ID has non-empty protein and ligand structure files.

    Args:
        pdb_ids: Set of 4-character lowercase PDB identifiers to check.
        structures_root: Root directory containing per-complex subdirectories
            (e.g., `structures_root / "1a0q" / "1a0q_protein.pdb"`).
        protein_suffix: Expected filename suffix for the full protein file.
        ligand_suffix: Expected filename suffix for the ligand file.

    Raises:
        FileNotFoundError: If `structures_root` does not exist, or if any
            complex directory, protein file, or ligand file is missing or empty.
    """
    if not structures_root.is_dir():
        raise FileNotFoundError(
            f"Structures root directory not found: {structures_root}"
        )

    missing_items = []
    for pdb_id in sorted(pdb_ids):
        complex_dir = structures_root / pdb_id
        protein_file = complex_dir / f"{pdb_id}{protein_suffix}"
        ligand_file = complex_dir / f"{pdb_id}{ligand_suffix}"

        if not complex_dir.is_dir():
            missing_items.append(f"{pdb_id}: missing directory {complex_dir}")
            continue

        if not protein_file.is_file() or protein_file.stat().st_size == 0:
            missing_items.append(f"{pdb_id}: missing or empty {protein_file.name}")

        if not ligand_file.is_file() or ligand_file.stat().st_size == 0:
            missing_items.append(f"{pdb_id}: missing or empty {ligand_file.name}")

    if missing_items:
        preview = "\n  ".join(missing_items[:15])
        extra = (
            f"\n  ... and {len(missing_items) - 15} more."
            if len(missing_items) > 15
            else ""
        )
        raise FileNotFoundError(
            f"Missing structural files for {len(missing_items)} entries:\n  "
            f"{preview}{extra}"
        )


def validate_and_partition_pdbbind2007(
    refined_index_path: Path,
    core_list_path: Path,
    structures_root: Path,
    protein_suffix: str = "_protein.pdb",
    ligand_suffix: str = "_ligand.mol2",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Executes all cardinality, affinity, and file-existence gates for PDBbind v.2007.

    Args:
        refined_index_path: Path to `INDEX_refined_data.2007`.
        core_list_path: Path to the 195-complex CASF-2007 core index/list file.
        structures_root: Directory containing extracted PDB complex folders.
        protein_suffix: Expected filename suffix for the full protein file.
        ligand_suffix: Expected filename suffix for the ligand file.

    Returns:
        A tuple `(train_df, test_df)` where:
            - `train_df`: DataFrame of the 1,105 training complexes.
            - `test_df`: DataFrame of the 195 core test complexes.

    Raises:
        AssertionError: If any partition count or subset condition fails.
        FileNotFoundError: If required index or coordinate files are missing.
        ValueError: If duplicate IDs or NaN affinities are detected.
    """
    refined_df = parse_refined_index(refined_index_path)
    core_195 = parse_core_list(core_list_path)
    refined_1300 = set(refined_df.index)

    # Gate 1: Verify exact partition counts and subset relationship
    assert len(core_195) == 195, (
        f"Expected 195 core complexes, found {len(core_195)}."
    )
    assert len(refined_1300) == 1300, (
        f"Expected 1,300 refined complexes, found {len(refined_1300)}."
    )
    assert core_195.issubset(refined_1300), (
        f"Core set is not a strict subset of the refined set. "
        f"Orphan core IDs: {sorted(core_195 - refined_1300)}"
    )

    train_1105 = refined_1300 - core_195
    assert len(train_1105) == 1105, (
        f"Expected 1,105 training complexes, found {len(train_1105)}."
    )

    # Gate 2: Fail fast if any protein or ligand coordinate file is missing
    verify_structural_files(
        pdb_ids=refined_1300,
        structures_root=structures_root,
        protein_suffix=protein_suffix,
        ligand_suffix=ligand_suffix,
    )

    # Partition into clean train and test DataFrames
    train_df = refined_df.loc[sorted(train_1105)].copy()
    train_df["split"] = "train"
    test_df = refined_df.loc[sorted(core_195)].copy()
    test_df["split"] = "test"
    return train_df, test_df

def main() -> None:
    """Runs the PDBbind v.2007 verification pipeline and saves split manifests."""
    # Update these paths to match your local directory structure
    base_dir = Path("././data/2007")
    refined_index_path = base_dir / "INDEX_refined_data.2007"
    core_list_path = base_dir / "INDEX_core_data.2007"
    structures_root = base_dir / "complexes"
    output_dir = base_dir / "manifests"
    print("Starting PDBbind v.2007 partition and integrity verification...")
    train_df, test_df = validate_and_partition_pdbbind2007(
        refined_index_path=refined_index_path,
        core_list_path=core_list_path,
        structures_root=structures_root,
        protein_suffix="_protein.pdb",
        ligand_suffix="_ligand.mol2",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_csv = output_dir / "pdbbind2007_train_1105.csv"
    test_csv = output_dir / "pdbbind2007_core_195.csv"
    train_df.to_csv(train_csv)
    test_df.to_csv(test_csv)
    print("All verification gates passed successfully!")
    print(f"  - Refined set total : {len(train_df) + len(test_df)} complexes")
    print(f"  - Train split saved : {len(train_df)} complexes -> {train_csv}")
    print(f"  - Core test saved   : {len(test_df)} complexes -> {test_csv}")
    print(
        f"  - Affinity range    : {train_df['affinity_pk'].min():.2f} to "
        f"{train_df['affinity_pk'].max():.2f} pK "
        f"({test_df['delta_g'].min():.2f} to {test_df['delta_g'].max():.2f} "
        f"kcal/mol in core)"
    )

if __name__ == "main":
    main()