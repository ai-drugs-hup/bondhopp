"""
Configuration file for data paths and other constants.

Environment Variable Configuration:
------------------------------------
Set DIFFUSION_HOPPING_DATA_ROOT to override the default data path
Or modify the default value in this file directly.
"""
import os
from pathlib import Path

# Default data root directory: <repository>/data. Set DIFFUSION_HOPPING_DATA_ROOT to read the data from
# somewhere else.
DEFAULT_DATA_ROOT = str(Path(__file__).resolve().parent / "data")
DATA_ROOT = os.environ.get("DIFFUSION_HOPPING_DATA_ROOT", DEFAULT_DATA_ROOT)

# Convert to Path object for easier manipulation
DATA_ROOT = Path(DATA_ROOT)
