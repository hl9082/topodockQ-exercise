'''
Author: Huy Le (hl9082)

Description:
Extracts and organizes PDB IDs from the 2007 dataset into train and test splits.
Generates corresponding CSV files with metadata for each split.
'''
import csv
import re
import shutil
from pathlib import Path

# ==========================================
# 1. DYNAMICALLY RESOLVE PROJECT PATHS
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_2007_DIR = PROJECT_ROOT / "data" / "2007"

REFINED_DIR = DATA_2007_DIR / "refined"
INDEX_FILE = DATA_2007_DIR / "2007_INDEX_refined.data"
ALL_TXT = DATA_2007_DIR / "all_data_2007.txt"
TEST_TXT = DATA_2007_DIR / "test_data_2007.txt"

TRAIN_OUT_DIR = DATA_2007_DIR / "train"
TEST_OUT_DIR = DATA_2007_DIR / "test"


# ==========================================
# 2. PARSE ALL PDB IDs FROM .TXT FILES
# ==========================================
def load_pdb_ids(txt_path: Path) -> set[str]:
    """
    Extracts all 4-character lowercase PDB IDs from a .txt file.

    Args:
        txt_path (Path): Path to the .txt file containing PDB IDs.

    Returns:
        set[str]: A set of 4-character lowercase PDB IDs found in the file.

    """
    # Ensure the input file exists before attempting to read it.
    if not txt_path.exists():
        raise FileNotFoundError(f"Missing split file: {txt_path}")

    # Compile a regex pattern to match 4-character PDB IDs starting with a digit.
    pdb_pattern = re.compile(r"\b([0-9][a-zA-Z0-9]{3})\b")
    pdb_ids = set()

    # Iterate through each line in the file and extract matching PDB IDs.
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            matches = pdb_pattern.findall(line)
            pdb_ids.update(m.lower() for m in matches)
    return pdb_ids


all_ids = load_pdb_ids(ALL_TXT)
test_ids = load_pdb_ids(TEST_TXT)

# Derive train_ids strictly as the complement of test_ids within all_ids
train_ids = all_ids - test_ids

# Sanity check: verify test_ids is a clean subset of all_ids
unexpected_test = test_ids - all_ids
if unexpected_test:
    print(f"Warning: {len(unexpected_test)} test IDs were not in all_data_2007.txt: {sorted(unexpected_test)}")

print(f"Total 2007 Refined IDs: {len(all_ids)}")
print(f"  -> Train set (all - test): {len(train_ids)}")
print(f"  -> Test set:               {len(test_ids)}")


# ==========================================
# 3. PARSE 2007_INDEX_refined.data FOR LABELS
# ==========================================
def load_index_metadata(index_path: Path) -> dict[str, dict]:
    """
    Parses binding affinity and metadata from 2007_INDEX_refined.data.

    Args:
        index_path (Path): Path to the 2007_INDEX_refined.data file.

    Returns:
        dict[str, dict]: A dictionary mapping PDB IDs to their metadata, including resolution, release year, and binding affinity information.

    
    """
    metadata = {}

    # Ensure the index file exists before attempting to read it.
    if not index_path.exists():
        print(f"Warning: {index_path} not found; CSVs will only contain PDB IDs.")
        return metadata

    # Open the index file and parse each line for metadata.
    with open(index_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pdb_id = parts[0].lower()
            metadata[pdb_id] = {
                "pdb_id": pdb_id,
                "resolution": parts[1] if len(parts) > 1 else "",
                "release_year": parts[2] if len(parts) > 2 else "",
                "neg_log_kd_ki": parts[3] if len(parts) > 3 else "",
                "kd_ki_raw": parts[4] if len(parts) > 4 else "",
            }
    return metadata


index_metadata = load_index_metadata(INDEX_FILE)


# ==========================================
# 4. CLASSIFY FOLDERS INTO train/ AND test/
# ==========================================
refined_folders = {
    folder.name.lower(): folder
    for folder in REFINED_DIR.iterdir()
    if folder.is_dir()
}


def build_split(split_name: str, target_ids: set[str], out_dir: Path):
    """
    Builds a dataset split by copying refined folders and generating a metadata CSV.

    Args:
        split_name (str): Name of the split (e.g., "train" or "test").
        target_ids (set[str]): Set of PDB IDs to include in this split.
        out_dir (Path): Output directory where the split folders will be copied.

    Returns:
        None
    
    
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_2007_DIR / f"{split_name}_index.csv"

    # Initialize counters for copied and missing folders.
    copied = 0
    missing = []

    # Open the CSV file for writing metadata.
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["pdb_id", "resolution", "release_year", "neg_log_kd_ki", "kd_ki_raw"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames) # Create a CSV writer with the specified fieldnames.
        writer.writeheader()
        # Iterate over each target PDB ID and write its metadata to the CSV.
        for pdb_id in sorted(target_ids):
            row = index_metadata.get(pdb_id, {"pdb_id": pdb_id})
            writer.writerow(row)

            if pdb_id in refined_folders:
                dest_folder = out_dir / pdb_id
                if not dest_folder.exists():
                    shutil.copytree(refined_folders[pdb_id], dest_folder)
                copied += 1
            else:
                missing.append(pdb_id)

    print(f"[{split_name.upper()}] Classified {copied}/{len(target_ids)} folders -> {out_dir}")
    print(f"[{split_name.upper()}] Saved metadata CSV -> {csv_path}")
    if missing:
        print(f"  Warning: {len(missing)} IDs not found in refined/: {missing}")


build_split("train", train_ids, TRAIN_OUT_DIR)
build_split("test", test_ids, TEST_OUT_DIR)
print("\nDataset classification complete!")
