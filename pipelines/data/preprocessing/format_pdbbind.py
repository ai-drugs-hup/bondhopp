"""Format the QED-filtered EGFR compounds as a PDBBind-style raw tree and cut the 80/10/10 split.

The ids are listed with ``os.listdir`` and shuffled with ``random.seed(42)``, so the split depends on the
directory listing order of the machine that ran it. The split id lists distributed with the data archive are
the authority for the released fine-tune. This script records how they were made.
Set BONDHOPP_EGFR_DATA to the folder holding autodock_dataset/, protein/ and qed_filtered_dataset.csv.
"""
import os
import shutil
import random
import pandas as pd

DATA_ROOT = os.environ.get("BONDHOPP_EGFR_DATA", "data/egfr_data")
SOURCE_RAW = os.path.join(DATA_ROOT, "autodock_dataset", "raw")
DEST_DATASET = os.path.join(DATA_ROOT, "pdbbind_filtered")
DEST_RAW = os.path.join(DEST_DATASET, "raw")
REFINED_SET = os.path.join(DEST_RAW, "refined-set")
V2020_SET = os.path.join(DEST_RAW, "v2020-other-PL")

def format_dataset():
    print(f"[INFO] Formatting {SOURCE_RAW} into PyTorch Geometric PDBBind format...")
    
    os.makedirs(REFINED_SET, exist_ok=True)
    os.makedirs(V2020_SET, exist_ok=True)
    
    # Load valid QED filtered IDs
    qed_csv = os.path.join(DATA_ROOT, "qed_filtered_dataset.csv")
    if not os.path.exists(qed_csv):
        print(f"[ERROR] {qed_csv} not found!")
        return
        
    df = pd.read_csv(qed_csv)
    # Convert 'id' column to list of strings
    valid_ids_raw = [str(x).strip() for x in df['id']]
    # Add CHEMBL prefix if it was added during autodock redocking
    valid_ids = [x if x.startswith("CHEMBL") else f"CHEMBL{x}" if x.isdigit() else x for x in valid_ids_raw]
    valid_ids = set(valid_ids)
    
    ids = []
    
    if os.path.exists(SOURCE_RAW):
        for item in os.listdir(SOURCE_RAW):
            if item not in valid_ids:
                continue
                
            src_dir = os.path.join(SOURCE_RAW, item)
            if os.path.isdir(src_dir):
                # Ensure the ligand.sdf exists!
                src_lig = os.path.join(src_dir, "ligand.sdf")
                if not os.path.exists(src_lig): continue
                
                ids.append(item)
                dest_dir = os.path.join(REFINED_SET, item)
                os.makedirs(dest_dir, exist_ok=True)
                
                # Copy receptor.pdb from protein/receptor.pdb because autodock_dataset/raw doesn't copy protein.pdb per ligand!
                # Wait, AutoDock pipeline didn't put protein.pdb in the folder? It didn't!
                src_prot = os.path.join(DATA_ROOT, "protein", "receptor.pdb")
                dest_prot = os.path.join(dest_dir, f"{item}_protein.pdb")
                if os.path.exists(src_prot):
                    shutil.copy(src_prot, dest_prot)
                    
                dest_lig = os.path.join(dest_dir, f"{item}_ligand.sdf")
                shutil.copy(src_lig, dest_lig)

    print(f"[INFO] Processed {len(ids)} complexes.")
    
    random.seed(42)
    random.shuffle(ids)
    
    n = len(ids)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train_ids = ids[:train_end]
    val_ids = ids[train_end:val_end]
    test_ids = ids[val_end:]
    
    splits = {
        "timesplit_no_lig_overlap_train": train_ids,
        "timesplit_no_lig_overlap_val": val_ids,
        "timesplit_test": test_ids
    }
    
    for split_name, split_list in splits.items():
        split_path = os.path.join(DEST_RAW, split_name)
        with open(split_path, "w") as f:
            for i in split_list:
                f.write(f"{i}\n")
        print(f"[INFO] Wrote {len(split_list)} IDs to {split_name}")
        
    print(f"[INFO] Formatting complete! Dataset is ready at {DEST_DATASET}")

if __name__ == "__main__":
    format_dataset()
