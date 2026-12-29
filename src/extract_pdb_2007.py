import os
import tarfile
import urllib.request

# Valid public S3 mirror hosted by DeepChem / MoleculeNet
urls = [
    "https://" + "deepchemdata.s3-us-west-1.amazonaws.com" + "/datasets/pdbbind_v2007.tar.gz",
]

base_dir = os.path.expanduser("~/.dgl/pdbbind_v2007")
archive_path = os.path.join(base_dir, "pdbbind_v2007_clean.tar.gz")
extracted_v2007_dir = os.path.join(base_dir, "home", "ubuntu", "v2007")

os.makedirs(base_dir, exist_ok=True)

# 1. Download the archive
if not os.path.exists(archive_path):
    for url in urls:
        try:
            print(f"Downloading from {url} ...")
            urllib.request.urlretrieve(url, archive_path)
            # Verify gzip magic bytes before extracting
            with open(archive_path, "rb") as f:
                if f.read(2) != b"\x1f\x8b":
                    raise ValueError("Downloaded file is not a valid gzip archive.")
            print("Download complete.")
            break
        except Exception as e:
            print(f"Failed from {url}: {e}")
            if os.path.exists(archive_path):
                try:
                    os.remove(archive_path)
                except OSError:
                    pass
    else:
        raise RuntimeError("Could not download pdbbind_v2007.tar.gz from any mirror.")

# 2. Extract the archive
if not os.path.exists(extracted_v2007_dir):
    print("Extracting archive...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=base_dir, filter="data")
    print("Extraction complete.")

# 3. Parse INDEX.2007.refined.data and INDEX.2007.core.data
def parse_pdbbind_2007_index(filepath):
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            records.append({
                "PDB_code": parts[0],
                "resolution": parts[1],
                "release_year": parts[2],
                "-logKd/Ki": float(parts[3]),
                "Kd/Ki": parts[4],
                "cluster_ID": " ".join(parts[5:]),
            })
    return records

refined_index_path = os.path.join(extracted_v2007_dir, "INDEX.2007.refined.data")
core_index_path = os.path.join(extracted_v2007_dir, "INDEX.2007.core.data")

refined_all = parse_pdbbind_2007_index(refined_index_path)
test_dataset = parse_pdbbind_2007_index(core_index_path)

# 4. Remove the 210 core test complexes from the 1,300 refined set
core_pdb_codes = {row["PDB_code"] for row in test_dataset}
train_dataset = [row for row in refined_all if row["PDB_code"] not in core_pdb_codes]

# 5. Print verification details
print("Data directory:", extracted_v2007_dir)
print("Training dataset's length:", len(train_dataset))
print("Training dataset's first 5 PDB IDs:", [r["PDB_code"] for r in train_dataset[:5]])
print("Testing dataset's length:", len(test_dataset))
print("Testing dataset's first 5 PDB IDs:", [r["PDB_code"] for r in test_dataset[:5]])
