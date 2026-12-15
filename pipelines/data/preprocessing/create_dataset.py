import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from diffusion_hopping.util import disable_obabel_and_rdkit_logging

if __name__ == "__main__":
    disable_obabel_and_rdkit_logging()
    load_dotenv()  # Load environment variables from .env file
    parser = argparse.ArgumentParser(
        prog="create_dataset.py",
        description="Create and preprocess dataset with given name",
        epilog="Example: python create_dataset.py pdbbind_filtered",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dataset_name",
        type=str,
        help="Name of the dataset (e.g., pdbbind_filtered, crossdocked_filtered)"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override data root directory"
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep the OpenBabel/reduce conversion scratch instead of clearing it at the end"
    )
    args = parser.parse_args()
    
    # Override DATA_ROOT if specified BEFORE importing modules that use it!
    if args.data_root:
        os.environ["DIFFUSION_HOPPING_DATA_ROOT"] = args.data_root
        
    # Now import the modules safely
    from utils._util_consistency import get_datamodule
    from config import DATA_ROOT
    
    print("=" * 70)
    print(f"Dataset Creation: {args.dataset_name}")
    print("=" * 70)
    print(f"Data root directory: {DATA_ROOT}")
    print(f"Dataset path: {DATA_ROOT / args.dataset_name}")
    print()
    
    # Check if data root exists
    if not DATA_ROOT.exists():
        print(f"⚠ Warning: Data root directory does not exist: {DATA_ROOT}")
        print("Creating directory...")
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Get data module
    # Scratch goes to a disk with room, not the home directory: the providers cannot unlink their converted
    # files inline (Ligand/Protein use them as backing store), so this directory grows with
    # every build. Override with $BONDHOPP_TMP.
    tmp_path = os.environ.get("BONDHOPP_TMP", os.path.join(tempfile.gettempdir(), "bondhopp-scratch"))
    os.makedirs(tmp_path, exist_ok=True)
    data_module = get_datamodule(args.dataset_name, data_dir=str(DATA_ROOT), tmp_dir=tmp_path)
    
    print(f"Configuration:")
    print(f"  Pre-transform: {data_module.pre_transform}")
    print(f"  Pre-filter: {data_module.pre_filter}")
    print(f"  Batch size: {data_module.hparams.batch_size}")
    print()
    
    # Setup training/validation data
    print("=" * 70)
    print("Processing training and validation data...")
    print("=" * 70)
    try:
        data_module.setup("fit")
        train_dataset = data_module.train_dataloader().dataset
        val_dataset = data_module.val_dataloader().dataset
        print(f"✓ Training set: {len(train_dataset)} samples")
        print(f"✓ Validation set: {len(val_dataset)} samples")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print()
        print("Please ensure the raw data files are in the correct location:")
        print(f"  {DATA_ROOT / args.dataset_name / 'raw'}")
        print()
        print("Refer to README.md for instructions on obtaining the dataset.")
        exit(1)
    except Exception as e:
        print(f"✗ Error during training/validation setup: {e}")
        raise
    
    print("=" * 70)
    print("Dataset creation completed successfully!")
    print("=" * 70)

    # Wipe the conversion scratch. It cannot be cleaned per-file during the build -- the
    # Ligand/Protein objects use those temp files as their backing store -- so it is only
    # safe to clear once the dataset is written. Skipping this is what grew a 28 GB pile.
    if not args.keep_scratch:
        freed = 0
        for name in ("obabel", "reduce", "chain_selection"):
            sub = Path(tmp_path) / name
            if not sub.is_dir():
                continue
            freed += sum(f.stat().st_size for f in sub.glob("*") if f.is_file())
            shutil.rmtree(sub, ignore_errors=True)
        print(f"Cleared conversion scratch under {tmp_path} ({freed / 1e9:.2f} GB)")
    else:
        print(f"Kept conversion scratch under {tmp_path} (--keep-scratch)")