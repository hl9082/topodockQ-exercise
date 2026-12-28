# dgl and dgllife both require PyTorch to function properly
import torch

from dgllife.data import PDBBind

# This part automatically downloads pdbbind_v2007.tar.gz to ~/.dgl/pdbbind_v2007/
# and removes the 210 core test complexes from the 1,300 refined set
train_dataset = PDBBind(subset='refined', pdb_versiom='v2007', remove_coreset_from_refinedset=True)

# This part gives us the testing dataset from PDBBind 2007 version.
test_dataset = PDBBind(subset='core',pdb_version='v2007')

# Print out the training dataset's length and first 5 PDB IDs for debugging
print("Training dataset's length:", len(train_dataset))
print("Training dataset's first 5 PDB IDs:", train_dataset.df["PDB_code"].head().tolist())

# Print out the testing dataset's length and first 5 PDB IDs for debugging
print("Testing dataset's length:", len(test_dataset))
print("Testing dataset's first 5 PDB IDs:", test_dataset.df["PDB_code"].head().tolist())